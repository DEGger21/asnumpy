/******************************************************************************
 * Copyright (c) 2025 AISS Group at Harbin Institute of Technology. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 ******************************************************************************/

#include <asnumpy/utils/npu_array.hpp>
#include <acl/acl.h>
#include <cstdint>
#include <pybind11/pybind11.h>
#include <stdexcept>
#include <string>
#include <utility>

extern "C" int AsNumpyLaunchPair(void*, void*, void*, void*, uint32_t, uint32_t);

namespace {
bool SupportsPair(const NPUArray& x) {
    constexpr int64_t maxElements = 1LL << 28;
    if (!x.tensorPtr || !x.device_address() || x.aclDtype != ACL_FLOAT ||
        reinterpret_cast<uintptr_t>(x.device_address()) % 32 || x.shape.empty() || x.shape.size() != x.strides.size()) {
        return false;
    }
    int64_t stride = 1;
    for (size_t i = x.shape.size(); i-- > 0;) {
        if (x.strides[i] != stride || x.shape[i] < 1 || x.shape[i] > maxElements / stride) {
            return false;
        }
        stride *= x.shape[i];
    }
    return static_cast<size_t>(stride) == x.tensorSize;
}

py::object FusedPair(const NPUArray& x, const NPUArray& a, const NPUArray& b, uint32_t mode) {
    if (mode > 1 || x.shape != a.shape || x.shape != b.shape || !SupportsPair(x) || !SupportsPair(a) ||
        !SupportsPair(b)) {
        return py::none();
    }
    const char* soc = aclrtGetSocName();
    if (!soc || std::string(soc).rfind("Ascend910B", 0) != 0) {
        return py::none();
    }
    NPUArray result(x.shape, ACL_FLOAT);
    if (!SupportsPair(result)) {
        return py::none();
    }
    // The default stream is synchronized before any of the four owners can be released.
    const int rc = AsNumpyLaunchPair(x.device_address(), a.device_address(), b.device_address(),
                                     result.device_address(), static_cast<uint32_t>(x.tensorSize), mode);
    if (rc != 0) {
        throw std::runtime_error("Ascend C fused pair failed: " + std::to_string(rc));
    }
    return py::cast(std::move(result));
}
} // namespace

void bind_fusion(pybind11::module_& module) { module.def("_fused_pair", &FusedPair); }
