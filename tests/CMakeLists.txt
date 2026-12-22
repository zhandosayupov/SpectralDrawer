add_executable(spectral_tests spectral_tests.cpp)
target_link_libraries(spectral_tests PRIVATE spectral)
add_test(NAME unit COMMAND spectral_tests)

add_executable(cuda_tests cuda_tests.cpp)
target_link_libraries(cuda_tests PRIVATE spectral)
add_test(NAME cuda_parity COMMAND cuda_tests)
set_tests_properties(cuda_parity PROPERTIES SKIP_RETURN_CODE 77)

find_package(Python3 COMPONENTS Interpreter)
if(Python3_FOUND)
  add_test(NAME end_to_end
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test_cli.py $<TARGET_FILE:spectral_draw>)
  set_tests_properties(end_to_end PROPERTIES SKIP_RETURN_CODE 77)
endif()
