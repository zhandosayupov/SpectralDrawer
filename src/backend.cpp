#include "spectral/backend.hpp"

#include <stdexcept>

namespace spectral {

std::unique_ptr<Backend> make_backend(Device device, const Csr& a, int columns) {
    return device == Device::cuda ? make_cuda_backend(a, columns) : make_cpu_backend(a, columns);
}

#ifndef SPECTRAL_HAS_CUDA
bool cuda_available() { return false; }

std::unique_ptr<Backend> make_cuda_backend(const Csr&, int) {
    throw std::runtime_error("this build has no CUDA support (configure with -DSPECTRAL_CUDA=ON)");
}
#endif

}  // namespace spectral
