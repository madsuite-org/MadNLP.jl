# TEST-LOCAL SHIM for DoubleFloats' GPUDouble32. Delete this file once DoubleFloats releases these
# methods (requested upstream): MadNLP's option defaults and the HS15 test model build values from
# Float64 (`T(1e-8)`, `T[0.5, Inf]`), the presets multiply a Float64 by a `T`, and
# `preset_perturbation` reads the exponent of `eps(T)`.
# MadNLP itself needs nothing else for GPUDouble32. Each method is defined only when calling it
# fails without the shim (Base's `exponent(::Real)` exists and throws, so `hasmethod` cannot tell),
# so the shim switches itself off once DoubleFloats has them.
import DoubleFloats
let G = DoubleFloats.GPUDouble32
    _works(f) = try; f(); true; catch; false; end
    if !_works(() -> G(1.5))
        @eval (::Type{$G})(x::Float64) = $G(DoubleFloats.Double32(x))   # exact: through Double32
        @eval Base.convert(::Type{$G}, x::Float64) = $G(x)
    end
    if !_works(() -> 1.5 * one(G))
        @eval Base.promote_rule(::Type{$G}, ::Type{Float64}) = $G
    end
    if !_works(() -> exponent(one(G)))
        @eval Base.exponent(x::$G) = exponent(DoubleFloats.words(x)[1])  # exponent of the leading word
    end
end
