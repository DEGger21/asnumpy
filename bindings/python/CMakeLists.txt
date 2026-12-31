# ******************************************************************************
#  * Copyright (c) 2025 AISS Group at Harbin Institute of Technology. All Rights Reserved.
#  *
#  * Licensed under the Apache License, Version 2.0 (the "License");
#  * you may not use this file except in compliance with the License.
#  * You may obtain a copy of the License at
#  *
#  * http://www.apache.org/licenses/LICENSE-2.0
#  *
#  * Unless required by applicable law or agreed to in writing, software
#  * distributed under the License is distributed on an "AS IS" BASIS,
#  * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  * See the License for the specific language governing permissions and
#  * limitations under the License.
#  ******************************************************************************

pybind11_add_module(_core
    module.cpp
    bind_array.cpp
    bind_cann.cpp
    bind_fft.cpp
    bind_linalg.cpp
    bind_math.cpp
    bind_logic.cpp
    bind_random.cpp
    bind_sorting.cpp
    bind_statistics.cpp
    bind_nn.cpp
    bind_testing.cpp
    bind_utils.cpp)

target_include_directories(_core
    PUBLIC
    ${CMAKE_SOURCE_DIR}/include
    ${Python_NumPy_INCLUDE_DIRS}
)

target_link_libraries(_core
    PUBLIC
    ascendcl
    runtime
    nnopbase
    opapi
    Python::NumPy
)
target_link_libraries(_core
    PUBLIC
    array
    cann
    dtypes
    utils
    linalg
    random
    math
    logic
    sorting
    statistics
    nn
)

# Install the compiled module
install(TARGETS _core
        LIBRARY DESTINATION "asnumpy"
        COMPONENT python)

option(ASNUMPY_ENABLE_FUSION "Build experimental Ascend C fusion kernels for 910B" OFF)
if(ASNUMPY_ENABLE_FUSION)
    find_program(BISHENG_EXECUTABLE bisheng HINTS "${ASCEND_CANN_PATH}/bin" REQUIRED)
    foreach(kernel IN ITEMS elementwise columns split vector_normalize inverse_trig)
        set(src "${CMAKE_SOURCE_DIR}/csrc/fusion/${kernel}.asc")
        set(obj "${CMAKE_CURRENT_BINARY_DIR}/asnumpy_${kernel}.o")
        add_custom_command(
            OUTPUT "${obj}"
            COMMAND "${BISHENG_EXECUTABLE}" -x asc --npu-arch=dav-2201 -O2 -fPIC
                    -c "${src}" -o "${obj}"
            DEPENDS "${src}" "${CMAKE_SOURCE_DIR}/csrc/fusion/mean_scaling.hpp"
            VERBATIM)
        set_source_files_properties("${obj}" PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
        target_sources(_core PRIVATE "${obj}")
    endforeach()
    set_property(SOURCE module.cpp bind_cann.cpp APPEND PROPERTY COMPILE_DEFINITIONS ASNUMPY_ENABLE_FUSION)
    target_sources(_core PRIVATE bind_fusion.cpp)
    target_link_libraries(_core PRIVATE ascendc_runtime)
endif()
