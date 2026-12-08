# Build rules from the owner (apply to every later task)

1. **CPU dry run first.** Every script or model runs on a small sample on the CPU (smoke mode, minutes) before any full run or any GPU use. The GPU is only for the learned components, after the dry run passes.
2. **Fast code.** Vectorised, one pass over the data where possible, no needless loops or repeated reads. If a step takes long, measure it on the sample and fix it before the full run.
3. **No arbitrary restrictions.** A limit, filter or threshold must come from the economics or the data's own structure. Never a cap "to be safe".
4. **Write from first principles, not by patching.** Before coding, state how the institution produces the record and what that implies (what an id identifies, what a zero means, what a sign means). Build the code so that the problem cannot arise, instead of fixing it after it shows up.
