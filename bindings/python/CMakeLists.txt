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
    set(pair_src "${CMAKE_SOURCE_DIR}/csrc/fusion/elementwise.asc")
    set(pair_obj "${CMAKE_CURRENT_BINARY_DIR}/asnumpy_fused_pair.o")
    add_custom_command(
        OUTPUT "${pair_obj}"
        COMMAND "${BISHENG_EXECUTABLE}" -x asc --npu-arch=dav-2201 -O2 -fPIC
                -c "${pair_src}" -o "${pair_obj}"
        DEPENDS "${pair_src}"
        VERBATIM)
    set_source_files_properties("${pair_obj}" PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
    set_property(SOURCE module.cpp APPEND PROPERTY COMPILE_DEFINITIONS ASNUMPY_ENABLE_FUSION)
    target_sources(_core PRIVATE bind_fusion.cpp "${pair_obj}")
    target_link_libraries(_core PRIVATE ascendc_runtime)
endif()
