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

#pragma once

#include "kernel_operator.h"

namespace asnumpy_fusion {
using namespace AscendC;

// Round sum / rows once, to nearest even. The vector divider can be one
// ULP off at non-power-of-two lengths. A one-ULP mean error survives
// centering and can dominate a small standard deviation. Only the
// reduction outputs use scalar arithmetic. The scaled significand fits in 40 bits.
__aicore__ inline uint32_t DivideByRows(uint32_t bits, uint32_t rows, uint32_t shift) {
    const uint32_t exponent = (bits >> 23) & 255;
    if (exponent == 255)
        return bits;
    constexpr uint32_t hidden = 1u << 23;
    const uint32_t mantissa = (bits & (hidden - 1)) | (exponent ? hidden : 0);
    const uint32_t biased = exponent ? exponent : 1;
    if ((static_cast<uint64_t>(mantissa) << shift) < (static_cast<uint64_t>(rows) << 23))
        ++shift;
    if (shift >= biased)
        shift = biased - 1; // Subnormal result.
    const uint64_t numerator = static_cast<uint64_t>(mantissa) << shift;
    uint32_t q = static_cast<uint32_t>(numerator / rows);
    const uint32_t twice = static_cast<uint32_t>(numerator - static_cast<uint64_t>(q) * rows) * 2;
    if (twice > rows || (twice == rows && (q & 1)))
        ++q;
    // Adding the implicit bit also carries into the exponent on rounding up.
    return (bits & 0x80000000u) | (((biased - 1 - shift) << 23) + q);
}

__aicore__ inline void OrderedMean(LocalTensor<float> sum, uint32_t rows, uint32_t w) {
    uint32_t shift = 0;
    while ((2u << shift) <= rows)
        ++shift;
    auto bits = sum.ReinterpretCast<uint32_t>();
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    for (uint32_t i = 0; i < w; ++i) {
        bits.SetValue(i, DivideByRows(bits.GetValue(i), rows, shift));
    }
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
}

// The reciprocal of a power of two is exact over these dimensions.
__aicore__ inline void ScaleMean(LocalTensor<float> sums, uint32_t elements, uint32_t count, float reciprocal) {
    if ((count & (count - 1)) == 0) {
        Muls(sums, sums, reciprocal, elements);
        PipeBarrier<PIPE_V>();
    } else {
        OrderedMean(sums, count, elements);
    }
}
} // namespace asnumpy_fusion
