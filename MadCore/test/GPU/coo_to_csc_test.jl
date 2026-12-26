# `coo_to_csc` on the device: the pattern and the map are the host's, and the entries are grouped by
# their destination in increasing order (the grouping that the value transfers read).
import Random

function test_coo_to_csc(AT)
    return @testset "COO to CSC on $(nameof(AT))" begin
        rng = Random.MersenneTwister(0)
        ext = Base.get_extension(MadCore, :MadCoreGPUExt)
        cases = [
            ("few duplicates", 300, 200, rand(rng, 1:300, 1000), rand(rng, 1:200, 1000)),
            ("many duplicates", 50, 40, rand(rng, 1:50, 20_000), rand(rng, 1:40, 20_000)),
            ("one entry", 3, 4, [2], [3]),
            ("no entries", 3, 4, Int[], Int[]),
            ("empty first and last columns", 20, 30, rand(rng, 1:20, 100), rand(rng, 10:15, 100)),
            # longer than what one thread sorts
            ("long column", 2000, 5, vcat(Random.shuffle(rng, 1:2000), [1, 2]), vcat(fill(2, 2000), [1, 5])),
            ("long group", 10, 10, vcat(fill(3, 2000), 1:10), vcat(fill(4, 2000), 1:10)),
        ]
        @testset "$name" for (name, m, n, I, J) in cases
            V = Float32.(rand(rng, -100:100, length(I)))
            coo = MadCore.SparseMatrixCOO(m, n, Int32.(I), Int32.(J), V)
            device_coo = MadCore.SparseMatrixCOO(m, n, AT(coo.I), AT(coo.J), AT(coo.V))
            csc, cscmap = MadCore.coo_to_csc(coo)
            device_csc, device_cscmap = MadCore.coo_to_csc(device_coo)
            @test size(device_csc) == size(csc)
            @test Array(device_csc.colPtr) == csc.colptr
            @test Array(device_csc.rowVal) == csc.rowval
            @test Array(device_cscmap) == cscmap

            pairs, ptr = ext._csc_grouping(device_cscmap)
            @test Array(pairs) == sort!(collect(zip(Int32.(cscmap), Int32.(eachindex(cscmap)))))
            @test Array(ptr) == cumsum([1; [count(==(s), cscmap) for s in eachindex(csc.rowval)]])

            # integers, so the sums do not depend on their order
            MadCore.transfer!(csc, coo, cscmap)
            MadCore.transfer!(device_csc, device_coo, device_cscmap)
            @test Array(device_csc.nzVal) == csc.nzval

            @test Array(MadCore.count_rows(device_coo.I, m)) == MadCore.count_rows(coo.I, m)
        end
    end
end
