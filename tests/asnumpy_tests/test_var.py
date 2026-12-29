# *****************************************************************************
# Copyright (c) 2025 AISS Group at Harbin Institute of Technology. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# *****************************************************************************

import numpy as np
import pytest

import asnumpy as ap


@pytest.mark.parametrize("dtype", [np.int32, np.bool_, np.float16, np.float32, np.float64])
@pytest.mark.parametrize("axis", [None, 0, -1, (0, 2), ()])
@pytest.mark.parametrize("keepdims", [False, True])
def test_var(dtype, axis, keepdims):
    x = np.arange(24).reshape(2, 3, 4).astype(dtype)
    expected = np.var(x, axis=axis, keepdims=keepdims)
    result = ap.var(ap.asarray(x), axis=axis, keepdims=keepdims)
    assert result.dtype == expected.dtype
    if expected.ndim:
        assert isinstance(result, ap.ndarray)
        result = result.to_numpy()
    np.testing.assert_allclose(result, expected, rtol=2e-3, atol=1e-6)


def test_var_ddof_and_dtype():
    x = np.array([[10001, 10002], [10003, 10007]], dtype=np.float32)
    actual = ap.var(ap.asarray(x), axis=0, ddof=1, dtype=np.float64)
    np.testing.assert_allclose(actual.to_numpy(), np.var(x, axis=0, ddof=1, dtype=np.float64))


def test_var_empty_and_bad_arguments():
    x = ap.asarray(np.empty((0, 3), dtype=np.float32))
    with pytest.warns(RuntimeWarning):
        assert np.isnan(ap.var(x, axis=0).to_numpy()).all()
    with pytest.raises(ValueError):
        ap.var(x, axis=(0, -2))
    with pytest.raises(NotImplementedError):
        ap.var(x, out=x)
    with pytest.raises(TypeError):
        ap.var(x, dtype=np.int32)
