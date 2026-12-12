"""Owner-approved scalar precision guards; no model, device or optimizer work."""
import math


def component_check(name, gradient_relative, cpu_loss, gpu_loss, limits):
    values = (gradient_relative, cpu_loss, gpu_loss)
    if not all(math.isfinite(v) for v in values):
        raise ValueError('Nonfinite CPU/GPU loss or gradient difference')
    gradient_limit = limits.get(name + '_gradient_relative', 1e-4)
    absolute_limit = limits.get(name + '_loss_absolute', 1e-5)
    # Relative loss tolerance is authorized only for the posterior component.
    relative_limit = limits.get('posterior_loss_relative') if name == 'posterior' else None
    difference = abs(gpu_loss - cpu_loss)
    if not math.isfinite(difference):
        raise ValueError('Nonfinite CPU/GPU loss difference')
    absolute_pass = difference <= absolute_limit
    relative_pass = relative_limit is not None and difference <= relative_limit * abs(cpu_loss)
    relative = difference / abs(cpu_loss) if cpu_loss else (0. if difference == 0 else None)
    return dict(gradient_relative_L2=gradient_relative, gradient_limit=gradient_limit,
                gradient_pass=gradient_relative <= gradient_limit,
                CPU_loss=cpu_loss, GPU_loss=gpu_loss, loss_absolute=difference,
                loss_relative=relative, loss_absolute_limit=absolute_limit,
                loss_relative_limit=relative_limit,
                relative_denominator='abs(CPU loss), no floor',
                loss_absolute_pass=absolute_pass, loss_relative_pass=relative_pass,
                loss_pass=absolute_pass or relative_pass,
                loss_rule='absolute OR relative' if relative_limit is not None else 'absolute only',
                passed=gradient_relative <= gradient_limit and (absolute_pass or relative_pass))
