"""讀 npz（裡面可能有 pandas 存出來的文字 object 陣列），不用不設限的 pickle：
object 陣列只允許還原成 numpy 陣列與 Python 的 str / int / float / None。"""
import io
import pickle
import zipfile

import numpy as np
from numpy.lib import format as npf

_ALLOWED = {("numpy", "ndarray"), ("numpy", "dtype"),
            ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
            ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
            ("builtins", "str"), ("builtins", "int"), ("builtins", "float")}


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in _ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"拒絕載入 {module}.{name}")


def load(path):
    out = {}
    with zipfile.ZipFile(path) as z:
        for n in z.namelist():
            f = io.BytesIO(z.read(n))
            version = npf.read_magic(f)
            read_header = npf.read_array_header_1_0 if version == (1, 0) else npf.read_array_header_2_0
            shape, fortran, dtype = read_header(f)
            if dtype.hasobject:
                a = _Unpickler(f).load()
                if not isinstance(a, np.ndarray):
                    raise ValueError(f"{n} 不是陣列")
                bad = {type(x).__name__ for x in a.ravel() if not isinstance(x, (str, int, float, type(None)))}
                if bad:
                    raise ValueError(f"{n} 裡有不允許的型別 {bad}")
            else:
                f.seek(0)
                a = npf.read_array(f, allow_pickle=False)
            out[n[:-4] if n.endswith(".npy") else n] = a
    return out
