# cuDNN through the Jacket SDK, in place of MLX's own FindCUDNN.cmake, which reads the version out of cudnn_version.h:
# the version is given here instead (cuDNN 9), and one library name is enough, the SDK forwards every cudnn* call.
find_path(CUDNN_INCLUDE_DIR cudnn.h HINTS ${CUDNN_INCLUDE_PATH} ${CUDAToolkit_INCLUDE_DIRS})
find_library(cudnn_LIBRARY cudnn HINTS ${CUDNN_LIBRARY_PATH} ${CUDAToolkit_LIBRARY_DIR})
set(CUDNN_MAJOR_VERSION 9)
include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(CUDNN REQUIRED_VARS CUDNN_INCLUDE_DIR cudnn_LIBRARY)
add_library(CUDNN::cudnn UNKNOWN IMPORTED)
set_target_properties(CUDNN::cudnn PROPERTIES INTERFACE_INCLUDE_DIRECTORIES "${CUDNN_INCLUDE_DIR}"
                                              IMPORTED_LOCATION "${cudnn_LIBRARY}")
add_library(CUDNN::cudnn_all INTERFACE IMPORTED)
target_link_libraries(CUDNN::cudnn_all INTERFACE CUDNN::cudnn)
target_include_directories(CUDNN::cudnn_all INTERFACE $<INSTALL_INTERFACE:include> $<BUILD_INTERFACE:${CUDNN_INCLUDE_DIR}>)
