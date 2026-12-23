# Compact-history progress publication recovery

The consumer stopped after1949complete archives (15592histories) when Windows refused to replace compact_history_progress.json with its fully written pending file (WinError5). Last archive SHA, source-policy manifest SHA and checksum index matched; metadata/archive counts both1949. No numerical validation failed. The exact locking process was not identified. A real Windows deny-delete handle reproduced the same exception, supporting an atomic-publication sharing conflict rather than a corrupt history target.

Only the stopped consumer now imports a dedicated JSON publisher. The payload is serialized and fsynced once before atomic replacement. WinError5/32/33 are retried with bounded exponential backoff totalling5.1seconds; each retry is logged. Other errors and persistent conflicts raise, leaving the pending payload for diagnosis. No lock is forcibly removed and no failure is silently ignored.

A CPU fixture held a real Windows handle denying deletion, released it after150ms and confirmed eventual atomic replacement. A persistent blocked destination correctly raised and retained its pending payload. No solver calls or optimizer updates were needed. The original consumer error and progress files are preserved under manual_resume/compact_progress_recovery.

The consumer resumed from existing checksummed archives. Simulator, seeds, histories, candidate grids, priors, policies and posterior calculations are unchanged. The active GPU preflight and policy producer source were not modified. Calibration remains35/40 at the report; disposable updates0/40. Bwas1997/2000. See actual live progress for later counts.
