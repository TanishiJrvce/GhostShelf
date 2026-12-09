"""MenuChoice: separating a seller's quantity menu from buyers' price response."""
# On Windows, loading pyarrow's parquet reader AFTER torch can crash with an access violation
# (a DLL conflict). Import it first so every entry point gets the safe order.
import pyarrow.dataset  # noqa: F401
import pyarrow.parquet  # noqa: F401
