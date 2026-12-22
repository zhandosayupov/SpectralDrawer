// CUDA backend built on cuSPARSE (SpMV) and cuBLAS (dense kernels). Uses host APIs only,
// so it needs no nvcc: a C++ compiler links it against the CUDA libraries.
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusparse.h>

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>

#include "spectral/backend.hpp"

namespace spectral {
namespace {

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}
void check(cublasStatus_t status, const char* what) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(what) + ": cuBLAS status " + std::to_string(status));
}
void check(cusparseStatus_t status, const char* what) {
    if (status != CUSPARSE_STATUS_SUCCESS)
        throw std::runtime_error(std::string(what) + ": " + cusparseGetErrorString(status));
}
#define SPECTRAL_CHECK(call) check(call, #call)

// Owning device allocation.
class Buffer {
public:
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { cudaFree(data_); }

    void allocate(std::size_t bytes) { SPECTRAL_CHECK(cudaMalloc(&data_, std::max<std::size_t>(bytes, 1))); }
    void upload(const void* host, std::size_t bytes) {
        allocate(bytes);
        if (bytes) SPECTRAL_CHECK(cudaMemcpy(data_, host, bytes, cudaMemcpyHostToDevice));
    }
    template <class T>
    T* as() const { return static_cast<T*>(data_); }

private:
    void* data_ = nullptr;
};

// Library handles and descriptors; a member so that a throwing constructor still releases them.
struct Handles {
    cublasHandle_t blas = nullptr;
    cusparseHandle_t sparse = nullptr;
    cusparseSpMatDescr_t matrix = nullptr;
    cusparseDnVecDescr_t x = nullptr;
    cusparseDnVecDescr_t y = nullptr;

    Handles() = default;
    Handles(const Handles&) = delete;
    Handles& operator=(const Handles&) = delete;
    ~Handles() {
        if (x) cusparseDestroyDnVec(x);
        if (y) cusparseDestroyDnVec(y);
        if (matrix) cusparseDestroySpMat(matrix);
        if (sparse) cusparseDestroy(sparse);
        if (blas) cublasDestroy(blas);
    }
};

class CudaBackend final : public Backend {
public:
    CudaBackend(const Csr& a, int columns) : n_(a.n), columns_(columns) {
        const std::size_t nnz = a.col.size();
        row_ptr_.upload(a.row_ptr.data(), a.row_ptr.size() * sizeof(int));
        col_.upload(a.col.data(), nnz * sizeof(int));
        val_.upload(a.val.data(), nnz * sizeof(double));
        const std::size_t cells = static_cast<std::size_t>(n_) * columns;
        v_.allocate(cells * sizeof(double));
        SPECTRAL_CHECK(cudaMemset(v_.as<double>(), 0, cells * sizeof(double)));
        coeffs_.allocate(columns * sizeof(double));

        SPECTRAL_CHECK(cublasCreate(&h_.blas));
        SPECTRAL_CHECK(cusparseCreate(&h_.sparse));
        SPECTRAL_CHECK(cusparseCreateCsr(&h_.matrix, n_, n_, static_cast<int64_t>(nnz), row_ptr_.as<int>(),
                                         col_.as<int>(), val_.as<double>(), CUSPARSE_INDEX_32I,
                                         CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F));
        SPECTRAL_CHECK(cusparseCreateDnVec(&h_.x, n_, column(0), CUDA_R_64F));
        SPECTRAL_CHECK(cusparseCreateDnVec(&h_.y, n_, column(columns > 1 ? 1 : 0), CUDA_R_64F));

        const double one = 1.0, zero = 0.0;
        std::size_t bytes = 0;
        SPECTRAL_CHECK(cusparseSpMV_bufferSize(h_.sparse, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, h_.matrix,
                                               h_.x, &zero, h_.y, CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT, &bytes));
        workspace_.allocate(bytes);
    }

    void set_column(int j, const double* host) override {
        SPECTRAL_CHECK(cudaMemcpy(column(j), host, n_ * sizeof(double), cudaMemcpyHostToDevice));
    }
    void get_column(int j, double* host) const override {
        SPECTRAL_CHECK(cudaMemcpy(host, column(j), n_ * sizeof(double), cudaMemcpyDeviceToHost));
    }

    void apply(int src, int dst) override {
        const double one = 1.0, zero = 0.0;
        SPECTRAL_CHECK(cusparseDnVecSetValues(h_.x, column(src)));
        SPECTRAL_CHECK(cusparseDnVecSetValues(h_.y, column(dst)));
        SPECTRAL_CHECK(cusparseSpMV(h_.sparse, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, h_.matrix, h_.x, &zero,
                                    h_.y, CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT, workspace_.as<void>()));
    }

    void project_out(int count, int j, double* coeffs) override {
        if (count == 0) return;
        const double one = 1.0, zero = 0.0, minus_one = -1.0;
        // Coefficients stay on the device between the two gemv calls.
        SPECTRAL_CHECK(cublasSetPointerMode(h_.blas, CUBLAS_POINTER_MODE_HOST));
        double* h = coeffs_.as<double>();
        SPECTRAL_CHECK(cublasDgemv(h_.blas, CUBLAS_OP_T, n_, count, &one, column(0), n_, column(j), 1, &zero, h, 1));
        SPECTRAL_CHECK(cublasDgemv(h_.blas, CUBLAS_OP_N, n_, count, &minus_one, column(0), n_, h, 1, &one,
                                   column(j), 1));
        SPECTRAL_CHECK(cudaMemcpy(coeffs, h, count * sizeof(double), cudaMemcpyDeviceToHost));
    }

    double norm(int j) const override {
        double result = 0.0;
        SPECTRAL_CHECK(cublasDnrm2(h_.blas, n_, column(j), 1, &result));
        return result;
    }

    void scale(int j, double alpha) override { SPECTRAL_CHECK(cublasDscal(h_.blas, n_, &alpha, column(j), 1)); }

    void rotate(int first, int m, int keep, const double* q) override {
        const std::size_t cells = static_cast<std::size_t>(n_) * keep;
        Buffer small, product;
        small.upload(q, static_cast<std::size_t>(m) * keep * sizeof(double));
        product.allocate(cells * sizeof(double));
        const double one = 1.0, zero = 0.0;
        SPECTRAL_CHECK(cublasDgemm(h_.blas, CUBLAS_OP_N, CUBLAS_OP_N, n_, keep, m, &one, column(first), n_,
                                   small.as<double>(), m, &zero, product.as<double>(), n_));
        SPECTRAL_CHECK(cudaMemcpy(column(first), product.as<double>(), cells * sizeof(double),
                                  cudaMemcpyDeviceToDevice));
    }

    void copy_column(int src, int dst) override {
        SPECTRAL_CHECK(cudaMemcpy(column(dst), column(src), n_ * sizeof(double), cudaMemcpyDeviceToDevice));
    }

private:
    double* column(int j) const { return v_.as<double>() + static_cast<std::size_t>(j) * n_; }

    int n_;
    int columns_;
    Buffer row_ptr_, col_, val_, v_, coeffs_, workspace_;
    Handles h_;
};

}  // namespace

bool cuda_available() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

std::unique_ptr<Backend> make_cuda_backend(const Csr& a, int columns) {
    if (!cuda_available()) throw std::runtime_error("no CUDA device found");
    return std::make_unique<CudaBackend>(a, columns);
}

}  // namespace spectral
