import unittest

import numpy as np

import src.transformer.backend as backend


class TestBackend(unittest.TestCase):
    def test_backend_exposes_cupy_and_numpy(self):
        self.assertTrue(hasattr(backend, "cp"))
        self.assertTrue(hasattr(backend, "np"))

    def test_cupy_handles_configured_float_arrays(self):
        array = backend.cp.asarray([1.0, 2.0], dtype=backend.cp.float32)

        self.assertEqual(array.dtype, np.dtype(np.float32))
        np.testing.assert_allclose(backend.cp.asnumpy(array), np.array([1.0, 2.0], dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
