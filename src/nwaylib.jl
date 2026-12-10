module nwaylib

using DataFrames
using Statistics
using Interpolations
using LinearAlgebra
using Dates
using FITSIO

# Export core spatial distance & coordinate utilities
export dist, dist3d, get_tablekeys, get_healpix_resolution_degrees

# Export catalog hashing and matching engines
export crossproduct, match_multiple, wraptable2fits, array2fits

# Export Bayesian likelihoods and posteriors
export log_posterior, posterior, unnormalised_log_posterior
export log_bf2, log_bf3, log_bf, log_bf_elliptical

# Export 2x2 matrix and elliptical error helpers
export assert_possemdef, matrix_add, matrix_multiply, matrix_invert, matrix_det
export apply_vector_right, apply_vector_left, vector_multiply, vector_normalised, apply_vABv
export make_covmatrix, make_invcovmatrix, convert_from_ellipse

# Export adaptive magnitude histogram & biasing functions
export ratio, fraction, fitfunc_histogram, adaptive_histograms, plot_fit

# Export logging helpers
export SimpleNwayLogger, log_message

# ==============================================================================
# CONSTANTS & LOGGING HELPERS
# ==============================================================================

const LOG_ARCSEC2RAD = log(3600.0 * 180.0 / pi)

"""
    SimpleNwayLogger

Fallback logger struct for console messaging during catalog matching operations.
"""
struct SimpleNwayLogger
    log::Function
end
SimpleNwayLogger() = SimpleNwayLogger((msg::String) -> println(msg))

"""
    log_message(logger, msg::String)

Dispatches log messages to custom logger, SimpleNwayLogger, or standard stdout.
"""
function log_message(logger, msg::String)
    if logger === nothing
        println(msg)
    elseif logger isa SimpleNwayLogger
        logger.log(msg)
    elseif hasfield(typeof(logger), :log)
        logger.log(msg)
    else
        println(msg)
    end
end

# ==============================================================================
# SPATIAL DISTANCE & COORDINATE UTILITIES
# ==============================================================================

"""
    dist(a_ra, a_dec, b_ra, b_dec)
    dist(apos, bpos)

Angular separation (in degrees) between two points on a sphere using the Vincenty formula.
http://en.wikipedia.org/wiki/Great-circle_distance
"""
function dist(a_ra::Real, a_dec::Real, b_ra::Real, b_dec::Real)
    lon1 = deg2rad(a_ra)
    lat1 = deg2rad(a_dec)
    lon2 = deg2rad(b_ra)
    lat2 = deg2rad(b_dec)

    sdlon = sin(lon2 - lon1)
    cdlon = cos(lon2 - lon1)
    slat1 = sin(lat1)
    slat2 = sin(lat2)
    clat1 = cos(lat1)
    clat2 = cos(lat2)

    num1 = clat2 * sdlon
    num2 = clat1 * slat2 - slat1 * clat2 * cdlon
    denominator = slat1 * slat2 + clat1 * clat2 * cdlon

    return rad2deg(atan(hypot(num1, num2), denominator))
end

function dist(apos::Tuple{Real, Real}, bpos::Tuple{Real, Real})
    return dist(apos[1], apos[2], bpos[1], bpos[2])
end

function dist(a_ra::AbstractArray, a_dec::AbstractArray, b_ra::AbstractArray, b_dec::AbstractArray)
    return dist.(a_ra, a_dec, b_ra, b_dec)
end

"""
    dist3d(a_ra, a_dec, b_ra, b_dec)
    dist3d(apos, bpos)

Angular separation, RA offset, and DEC offset (all in degrees) between two points on a sphere.
Computes tangent-plane / spherical offset coordinates (separation, dra, ddec).
"""
function dist3d(a_ra::Real, a_dec::Real, b_ra::Real, b_dec::Real)
    if a_ra == -99 || a_dec == -99 || b_ra == -99 || b_dec == -99 || isnan(a_ra) || isnan(b_ra)
        return (NaN, NaN, NaN)
    end

    sep = dist(a_ra, a_dec, b_ra, b_dec)
    ddec = b_dec - a_dec

    dra_raw = b_ra - a_ra
    while dra_raw > 180.0
        dra_raw -= 360.0
    end
    while dra_raw < -180.0
        dra_raw += 360.0
    end

    mean_dec = deg2rad((a_dec + b_dec) / 2.0)
    dra = dra_raw * cos(mean_dec)

    return (sep, dra, ddec)
end

function dist3d(apos::Tuple{Real, Real}, bpos::Tuple{Real, Real})
    return dist3d(apos[1], apos[2], bpos[1], bpos[2])
end

function dist3d(a_ra::AbstractVector, a_dec::AbstractVector, b_ra::AbstractVector, b_dec::AbstractVector)
    n = length(a_ra)
    sep = Vector{Float64}(undef, n)
    dra = Vector{Float64}(undef, n)
    ddec = Vector{Float64}(undef, n)
    for i in 1:n
        sep[i], dra[i], ddec[i] = dist3d(a_ra[i], a_dec[i], b_ra[i], b_dec[i])
    end
    return sep, dra, ddec
end

"""
    get_tablekeys(table, name::String, tablename::String="")

Case-insensitive column lookup for a DataFrame, Dict, or NamedTuple.
Matches exact uppercase column name first, then startswith prefix. Throws an error if missing.
"""
function get_tablekeys(table, name::String, tablename::String="")
    colnames = if table isa DataFrame
        names(table)
    elseif table isa Dict
        collect(keys(table))
    elseif table isa NamedTuple
        string.(keys(table))
    else
        string.(propertynames(table))
    end

    name_up = uppercase(name)
    sorted_keys = sort(colnames, by = k -> uppercase(k) == name_up ? 0 : startswith(uppercase(k), name_up) ? 1 : 2)

    if isempty(sorted_keys) || !startswith(uppercase(sorted_keys[1]), name_up)
        error("ERROR: No \"$name\" column found in input catalogue \"$tablename\". Only have: $(join(colnames, ", "))")
    end
    return sorted_keys[1]
end

"""
    get_healpix_resolution_degrees(nside::Int)

Calculates the HEALPix pixel resolution in degrees for a given `nside`, including safety containment factor 0.7.
"""
function get_healpix_resolution_degrees(nside::Int)
    resol = sqrt(pi / (3.0 * nside^2)) / pi * 180.0
    resfactor = 0.7
    return resfactor * resol
end

# ==============================================================================
# HASHING & CATALOG CROSS-MATCHING ENGINES
# ==============================================================================

"""
    crossproduct(radectables, err, logger=nothing; pairwise_errs=[])

Computes spatial hash buckets and candidate Cartesian matches across multiple catalogs within search radius `err` (in degrees).
Returns an N x M matrix of 1-based row indices, where -1 represents a missing counterpart option.
"""
function crossproduct(radectables::Vector{<:Tuple{AbstractVector, AbstractVector}}, err::Real, logger=nothing; pairwise_errs::Vector=[])
    use_flat_bins = true
    for (ra, dec) in radectables
        if !(err < 1.0 && all(ra .> 10.0 * err) && all(ra .< 360.0 - 10.0 * err) && all(abs.(dec) .< 45.0))
            use_flat_bins = false
            break
        end
    end

    if use_flat_bins
        log_message(logger, "matching: using fast flat-sky approximation for this match")
    else
        nside = 1
        for nside_next_exp in 0:29
            ns_next = 2^nside_next_exp
            dist_neighbors_comp = get_healpix_resolution_degrees(ns_next)
            if dist_neighbors_comp < err
                break
            end
            nside = ns_next
        end
        resol = get_healpix_resolution_degrees(nside) * 3600.0
        log_message(logger, "matching: healpix hashing on pixel resolution ~ $resol arcsec (nside=$nside)")
    end

    n_cats = length(radectables)
    buckets = Dict{Tuple{Int, Int}, Vector{Vector{Int}}}()

    for (ti, (ra_table, dec_table)) in enumerate(radectables)
        if use_flat_bins
            for (ei, (ra, dec)) in enumerate(zip(ra_table, dec_table))
                i = floor(Int, ra / err)
                j = floor(Int, dec / err)

                for (jj, ii) in ((j, i), (j, i+1), (j+1, i), (j+1, i+1))
                    k = (ii, jj)
                    if ti == 1
                        if !haskey(buckets, k)
                            buckets[k] = [Vector{Int}() for _ in 1:n_cats]
                        end
                        push!(buckets[k][1], ei)
                    else
                        if haskey(buckets, k)
                            push!(buckets[k][ti], ei)
                        end
                    end
                end
            end
        else
            for (ei, (ra, dec)) in enumerate(zip(ra_table, dec_table))
                i = floor(Int, ra / err)
                j = floor(Int, dec / err)
                for (jj, ii) in ((j-1, i-1), (j-1, i), (j-1, i+1), (j, i-1), (j, i), (j, i+1), (j+1, i-1), (j+1, i), (j+1, i+1))
                    k = (ii, jj)
                    if ti == 1
                        if !haskey(buckets, k)
                            buckets[k] = [Vector{Int}() for _ in 1:n_cats]
                        end
                        push!(buckets[k][1], ei)
                    else
                        if haskey(buckets, k)
                            push!(buckets[k][ti], ei)
                        end
                    end
                end
            end
        end
    end

    results_set = Set{Vector{Int}}()
    log_message(logger, "matching: collecting from $(length(buckets)) buckets ...")

    for (k, lists) in buckets
        lists_with_missing = Vector{Vector{Int}}(undef, n_cats)
        lists_with_missing[1] = sort(lists[1])
        for c in 2:n_cats
            lists_with_missing[c] = sort(unique(vcat([-1], lists[c])))
        end

        for prod_tuple in Iterators.product(lists_with_missing...)
            match_vec = collect(Int, prod_tuple)

            if !isempty(pairwise_errs)
                valid_pair = true
                for (ti, tj, errij) in pairwise_errs
                    idx_i = match_vec[ti]
                    idx_j = match_vec[tj]
                    if idx_i > 0 && idx_j > 0
                        ra_i, dec_i = radectables[ti][1][idx_i], radectables[ti][2][idx_i]
                        ra_j, dec_j = radectables[tj][1][idx_j], radectables[tj][2][idx_j]
                        if dist(ra_i, dec_i, ra_j, dec_j) >= errij
                            valid_pair = false
                            break
                        end
                    end
                end
                if valid_pair
                    push!(results_set, match_vec)
                end
            else
                push!(results_set, match_vec)
            end
        end
    end

    sorted_results = sort(collect(results_set))
    if isempty(sorted_results)
        return Matrix{Int}(undef, 0, n_cats)
    end

    res_matrix = Matrix{Int}(undef, length(sorted_results), n_cats)
    for row in 1:length(sorted_results)
        res_matrix[row, :] = sorted_results[row]
    end

    log_message(logger, "matching: $(size(res_matrix, 1)) unique matches from cartesian product.")
    return res_matrix
end

"""
    match_multiple(tables, table_names, err; circular=true, pairwise_errs=[], logger=nothing)

Computes the cartesian match product of all possible catalog matches limited to maximum distance `err` (in degrees).
Merges input DataFrames, computes separation columns, and returns (results_matrix, merged_dataframe, header_dict).
"""
function match_multiple(
    tables::Vector{<:DataFrame},
    table_names::Vector{String},
    err::Real;
    circular::Bool = true,
    pairwise_errs::Vector = [],
    logger = nothing
)
    log_message(logger, "")
    log_message(logger, "matching with $(err * 3600.0) arcsec radius")

    ra_keys = [get_tablekeys(t, "RA", name) for (t, name) in zip(tables, table_names)]
    dec_keys = [get_tablekeys(t, "DEC", name) for (t, name) in zip(tables, table_names)]

    log_message(logger, "    using RA  columns: $(join(ra_keys, ", "))")
    log_message(logger, "    using DEC columns: $(join(dec_keys, ", "))")

    radectables = [(Vector{Float64}(t[!, ra_key]), Vector{Float64}(t[!, dec_key])) for (t, ra_key, dec_key) in zip(tables, ra_keys, dec_keys)]

    raw_matches = crossproduct(radectables, err, logger; pairwise_errs=pairwise_errs)
    n_matches = size(raw_matches, 1)

    log_message(logger, "merging catalog columns for $n_matches matches ...")

    out_df = DataFrame()
    for (t_idx, (tbl, name)) in enumerate(zip(tables, table_names))
        matched_indices = raw_matches[:, t_idx]
        for col_name in names(tbl)
            out_col_name = "$(name)_$(col_name)"
            col_data = tbl[!, col_name]

            new_col = Vector{Any}(undef, n_matches)
            for m in 1:n_matches
                idx = matched_indices[m]
                if idx > 0
                    new_col[m] = col_data[idx]
                else
                    if eltype(col_data) <: Real
                        new_col = fill(-99.0, n_matches)
                        for m in 1:n_matches
                            idx = matched_indices[m]
                            idx > 0 && (new_col[m] = Float64(col_data[idx]))
                        end
                    else
                        new_col = fill("", n_matches)
                        for m in 1:n_matches
                            idx = matched_indices[m]
                            idx > 0 && (new_col[m] = string(col_data[idx]))
                end
            end
            out_df[!, Symbol(out_col_name)] = new_col
        end
    end

    max_sep_arcsec = zeros(Float64, n_matches)
    n_cats = length(tables)

    for i in 1:n_cats
        a_ra = Vector{Float64}(out_df[!, Symbol("$(table_names[i])_$(ra_keys[i])")])
        a_dec = Vector{Float64}(out_df[!, Symbol("$(table_names[i])_$(dec_keys[i])")])

        for j in 1:(i-1)
            sep_key = "Separation_$(table_names[i])_$(table_names[j])"
            b_ra = Vector{Float64}(out_df[!, Symbol("$(table_names[j])_$(ra_keys[j])")])
            b_dec = Vector{Float64}(out_df[!, Symbol("$(table_names[j])_$(dec_keys[j])")])

            sep_val, dra_val, ddec_val = dist3d(a_ra, a_dec, b_ra, b_dec)
            out_df[!, Symbol(sep_key)] = sep_val .* 3600.0

            if !circular
                out_df[!, Symbol("$(sep_key)_ra")] = dra_val .* 3600.0
                out_df[!, Symbol("$(sep_key)_dec")] = ddec_val .* 3600.0
            end

            for m in 1:n_matches
                s = out_df[m, Symbol(sep_key)]
                if !isnan(s)
                    max_sep_arcsec[m] = max(max_sep_arcsec[m], s)
                end
            end
        end
    end

    out_df[!, :Separation_max] = max_sep_arcsec

    ncat_col = zeros(Int, n_matches)
    for m in 1:n_matches
        ncat_col[m] = count(x -> x > 0, raw_matches[m, :])
    end
    out_df[!, :ncat] = ncat_col

    mask = max_sep_arcsec .< (err * 3600.0)
    final_df = out_df[mask, :]
    final_matches = raw_matches[mask, :]

    header_dict = Dict{String, String}(
        "COLS_RA" => join(["$(name)_$(ra_key)" for (name, ra_key) in zip(table_names, ra_keys)], " "),
        "COLS_DEC" => join(["$(name)_$(dec_key)" for (name, dec_key) in zip(table_names, dec_keys)], " ")
    )

    log_message(logger, "matching: $(size(final_df, 1)) matches after filtering by search radius")
    log_message(logger, "")

    return (final_matches, final_df, header_dict)
end

"""
    wraptable2fits(df::DataFrame, filename::String, extname::String="MATCHED")

Writes a DataFrame catalog to a FITS table file with DATE and ANALYSIS header cards.
"""
function wraptable2fits(df::DataFrame, filename::String, extname::String="MATCHED")
    colnames = String.(names(df))
    coldata = [df[!, c] for c in names(df)]
    hdr = FITSHeader(
        ["DATE", "ANALYSIS"],
        [string(Dates.now()), "NWAY matching"],
        ["Creation date", "Analysis software"]
    )
    FITS(filename, "w") do f
        write(f, colnames, coldata; hdutype=TableHDU, name=extname, header=hdr)
    end
    return filename
end

"""
    array2fits(df::DataFrame, filename::String, extname::String="MATCHED")

Convenience wrapper to export a DataFrame table to a FITS table file.
"""
function array2fits(df::DataFrame, filename::String, extname::String="MATCHED")
    return wraptable2fits(df, filename, extname)
end

# ==============================================================================
# BAYESIAN PROBABILISTIC CROSS-IDENTIFICATION (Budavári & Szalay 2008)
# ==============================================================================

"""
    log_posterior(prior, log_bf)

Returns log10 posterior probability normalized against alternative hypothesis that sources are unrelated.
"""
function log_posterior(prior::Real, log_bf::Real)
    return -log10(1.0 + (1.0 - prior) * 10.0^(-log_bf - log10(prior)))
end

"""
    posterior(prior, log_bf)

Returns posterior probability normalized against alternative hypothesis that sources are unrelated.
"""
function posterior(prior::Real, log_bf::Real)
    term = (1.0 - prior) * 10.0^(-log_bf - log10(prior))
    return 1.0 / (1.0 + term)
end

"""
    unnormalised_log_posterior(prior, log_bf, ncat=0)

Returns posterior probability without normalization against alternatives.
"""
function unnormalised_log_posterior(prior::Real, log_bf::Real, ncat::Int=0)
    return log_bf + log10(prior)
end

"""
    log_bf2(psi, s1, s2)

log10 of 2-way Bayes factor (Budavári & Szalay 2008 eq. 16).
psi: separation in arcsec; s1, s2: positional errors (sigma) in arcsec.
"""
function log_bf2(psi::Real, s1::Real, s2::Real)
    s = s1*s1 + s2*s2
    exponent_term = log(2.0) + 2.0 * LOG_ARCSEC2RAD - log(s) - (psi*psi) / (2.0 * s)
    return exponent_term * log10(exp(1.0))
end

"""
    log_bf3(p12, p23, p31, s1, s2, s3)

log10 of 3-way Bayes factor (Budavári & Szalay 2008 eq. 17).
"""
function log_bf3(p12::Real, p23::Real, p31::Real, s1::Real, s2::Real, s3::Real)
    ss1 = s1 * s1
    ss2 = s2 * s2
    ss3 = s3 * s3
    s = ss1*ss2 + ss2*ss3 + ss3*ss1
    q = ss3 * p12^2 + ss1 * p23^2 + ss2 * p31^2
    exponent_term = log(4.0) + 4.0 * LOG_ARCSEC2RAD - log(s) - q / (2.0 * s)
    return exponent_term * log10(exp(1.0))
end

"""
    log_bf(p, s)

log10 of multi-way Bayes factor for N catalogs (Budavári & Szalay 2008 eq. 18).
p: separations matrix (NxN); s: positional errors (length N vector).
"""
function log_bf(p::AbstractMatrix{T}, s::AbstractVector{<:Real}) where T <: Real
    n = length(s)
    w = 1.0 ./ (s .^ 2)
    norm = (n - 1) * log(2.0) + 2.0 * (n - 1) * LOG_ARCSEC2RAD
    wsum = sum(w)
    slog = sum(log.(w)) - log(wsum)
    q = 0.0
    for i in 1:n
        for j in (i+1):n
            q += w[i] * w[j] * p[i, j]^2
        end
    end
    exponent = -q / (2.0 * wsum)
    return (norm + slog + exponent) * log10(exp(1.0))
end

function log_bf(p::AbstractMatrix{<:AbstractVector}, s::AbstractVector{<:AbstractVector})
    n = length(s)
    w = [si .^-2.0 for si in s]
    norm = (n - 1) * log(2.0) + 2.0 * (n - 1) * LOG_ARCSEC2RAD
    wsum = sum(w)
    slog = sum(log.(w)) .- log.(wsum)
    q = zero(wsum)
    for i in 1:n
        for j in (i+1):n
            q .+= w[i] .* w[j] .* (p[i, j].^2)
        end
    end
    exponent = .- q ./ (2.0 .* wsum)
    return (norm .+ slog .+ exponent) .* log10(exp(1.0))
end

# ==============================================================================
# VECTORIZED 2X2 MATRIX & ELLIPSE UTILITIES
# ==============================================================================

"""
    assert_possemdef(M)

Checks that 2x2 matrix M = ((a11, a12), (a21, a22)) is positive semi-definite.
"""
function assert_possemdef(M)
    (a11, a12), (a21, a22) = M
    tr = a11 .+ a22
    det = a11 .* a22 .- a12 .* a12
    mask = isapprox.(tr .^ 2, 4.0 .* det)
    if all(mask)
        return true
    end
    ev1 = (tr[.!mask] .+ sqrt.(max.(0.0, tr[.!mask].^2 .- 4.0 .* det[.!mask]))) ./ 2.0
    ev2 = (tr[.!mask] .- sqrt.(max.(0.0, tr[.!mask].^2 .- 4.0 .* det[.!mask]))) ./ 2.0
    @assert all(ev1 .>= 0) "EV1 negative in assert_possemdef"
    @assert all(ev2 .>= 0) "EV2 negative in assert_possemdef"
    return true
end

"""
    matrix_add(A, B)

2D matrix addition for 2x2 tuples.
"""
function matrix_add(A, B)
    (a11, a12), (a21, a22) = A
    (b11, b12), (b21, b22) = B
    return ((a11 .+ b11, a12 .+ b12), (a21 .+ b21, a22 .+ b22))
end

"""
    matrix_multiply(A, B)

2D matrix multiplication for 2x2 tuples.
"""
function matrix_multiply(A, B)
    (a11, a12), (a21, a22) = A
    (b11, b12), (b21, b22) = B
    return (
        (a11 .* b11 .+ a12 .* b21, a11 .* b12 .+ a12 .* b22),
        (a21 .* b11 .+ a22 .* b21, a21 .* b12 .+ a22 .* b22)
    )
end

"""
    matrix_invert(A)

2D matrix inversion for 2x2 tuple.
"""
function matrix_invert(A)
    (a, b), (c, d) = A
    det = a .* d .- c .* b
    F = 1.0 ./ det
    @assert all(F .> 0) "Determinant is not positive"
    return ((F .* d, -F .* b), (-F .* c, F .* a))
end

"""
    matrix_det(A)

2D matrix determinant for 2x2 tuple.
"""
function matrix_det(A)
    (a, b), (c, d) = A
    return a .* d .- b .* c
end

"""
    apply_vector_right(A, b)

Multiply 2D matrix A with 2D vector b = (b1, b2).
"""
function apply_vector_right(A, b)
    (a11, a12), (a21, a22) = A
    b1, b2 = b
    return (a11 .* b1 .+ a12 .* b2, a21 .* b1 .+ a22 .* b2)
end

"""
    apply_vector_left(a, B)

Multiply 2D vector a^T = (a1, a2) with 2D matrix B.
"""
function apply_vector_left(a, B)
    a1, a2 = a
    (b11, b12), (b21, b22) = B
    return (a1 .* b11 .+ a2 .* b21, a1 .* b12 .+ a2 .* b22)
end

"""
    vector_multiply(a, b)

Dot product of two 2D vectors a = (a1, a2), b = (b1, b2).
"""
function vector_multiply(a, b)
    a1, a2 = a
    b1, b2 = b
    return a1 .* b1 .+ a2 .* b2
end

"""
    vector_normalised(v)

Unit vector of 2D vector v = (v1, v2).
"""
function vector_normalised(v)
    v1, v2 = v
    vnorm = sqrt.(v1.^2 .+ v2.^2)
    is_zero = (vnorm .== 0)
    u1 = ifelse.(is_zero, 2.0^(-0.5), v1 ./ (vnorm .+ 1e-300))
    u2 = ifelse.(is_zero, 2.0^(-0.5), v2 ./ (vnorm .+ 1e-300))
    return (u1, u2)
end

"""
    apply_vABv(v, A, B)

Computes v^T (A + B) v.
"""
function apply_vABv(v, A, B)
    return vector_multiply(v, apply_vector_right(matrix_add(A, B), v))
end

"""
    make_covmatrix(sigma_x, sigma_y, rho=0)

Creates covariance matrix from standard deviations and correlation rho.
"""
function make_covmatrix(sigma_x, sigma_y, rho=0)
    cov_xy = rho .* sigma_x .* sigma_y
    return ((sigma_x.^2, cov_xy), (cov_xy, sigma_y.^2))
end

"""
    make_invcovmatrix(sigma_x, sigma_y, rho=0)

Creates inverse covariance matrix from standard deviations and correlation rho.
"""
function make_invcovmatrix(sigma_x, sigma_y, rho=0)
    det = sigma_x.^2 .* sigma_y.^2 .* (1.0 .- rho.^2)
    F = 1.0 ./ det
    cov_xy = rho .* sigma_x .* sigma_y
    return ((F .* sigma_y.^2, -F .* cov_xy), (-F .* cov_xy, F .* sigma_x.^2))
end

"""
    convert_from_ellipse(a, b, phi)

Creates covariance parameters (sigma_x, sigma_y, rho) from ellipse semi-major axis a,
semi-minor axis b, and position angle phi (Pineau et al. 2016 eq. 8-10).
"""
function convert_from_ellipse(a, b, phi)
    a2 = a.^2
    b2 = b.^2
    s = sin.(phi)
    c = cos.(phi)
    s2 = s.^2
    c2 = c.^2
    sigma_x = sqrt.(a2 .* s2 .+ b2 .* c2)
    sigma_y = sqrt.(a2 .* c2 .+ b2 .* s2)
    rho = c .* s .* (a2 .- b2) ./ (sigma_x .* sigma_y)
    return (sigma_x, sigma_y, rho)
end

"""
    log_bf_elliptical(separations_ra, separations_dec, pos_errors)

log10 of multi-way Bayes factor with elliptical positional errors.
"""
function log_bf_elliptical(separations_ra, separations_dec, pos_errors)
    n_cats = length(pos_errors)
    error_matrices = [make_invcovmatrix(si, sj, rho) for (si, sj, rho) in pos_errors]
    circ_pos_errors = [sqrt.((si.^2 .+ sj.^2) ./ 2.0) for (si, sj, rho) in pos_errors]

    new_separations = Matrix{Vector{Float64}}(undef, n_cats, n_cats)

    for i in 1:n_cats
        for j in 1:n_cats
            if i < j
                v = (separations_ra[i, j], separations_dec[i, j])
                d2 = vector_multiply(v, v)
                d = sqrt.(d2)

                vnormed = vector_normalised(v)
                wi = vector_multiply(apply_vector_left(vnormed, error_matrices[i]), vnormed)
                wj = vector_multiply(apply_vector_left(vnormed, error_matrices[j]), vnormed)

                dist_ratio = (circ_pos_errors[i].^2 .+ circ_pos_errors[j].^2) ./ (1.0 ./ wi .+ 1.0 ./ wj)
                new_separations[i, j] = d .* (dist_ratio .^ -0.5)
            end
        end
    end

    return log_bf(new_separations, circ_pos_errors)
end

# ==============================================================================
# MAGNITUDE HISTOGRAMS & ADAPTIVE BIASING
# ==============================================================================

"""
    ratio(hist_sel, hist_all)

Ratio between selected and all histograms. Sets ratio to 100 where hist_all == 0.
"""
function ratio(hist_sel::AbstractVector, hist_all::AbstractVector)
    r = zeros(Float64, length(hist_all))
    for i in eachindex(hist_all)
        r[i] = hist_all[i] == 0 ? 100.0 : hist_sel[i] / hist_all[i]
    end
    return r
end

"""
    fraction(bin_mag, hist_sel, hist_all)

Fraction of selected sources normalized by average ratio.
"""
function fraction(bin_mag::AbstractVector, hist_sel::AbstractVector, hist_all::AbstractVector)
    m = hist_all .> 0
    hist_sel_m = hist_sel[m]
    hist_all_m = hist_all[m]
    ratio_m = hist_sel_m ./ hist_all_m
    delta = (bin_mag[2:end] .- bin_mag[1:end-1])[m]

    avg = sum(ratio_m .* hist_all_m .* delta) / sum(delta .* hist_all_m)
    @assert avg != 0 "Average normalized fraction cannot be zero"

    r = ones(Float64, length(hist_all))
    r[m] = hist_sel_m ./ hist_all_m ./ avg
    @assert all(isfinite.(r)) "Non-finite values found in fraction"
    @assert all(r .> 0) "Non-positive values found in fraction"
    return r
end

"""
    fitfunc_histogram(bin_mag, hist_sel, hist_all)

Creates step/linear interpolation function for magnitude/property biasing.
"""
function fitfunc_histogram(bin_mag::AbstractVector, hist_sel::AbstractVector, hist_all::AbstractVector)
    bin_n = ratio(hist_sel, hist_all)
    vals = vcat(bin_n, bin_n[end])
    return constant_interpolation(bin_mag, vals; extrapolation_bc = NaN)
end

"""
    adaptive_histograms(mag_all, mag_sel; weights=nothing)

Creates adaptively binned histograms of mag_all and mag_sel based on cumulative distribution of mag_sel.
Returns (x_bins, hist_sel, hist_all).
"""
function adaptive_histograms(mag_all::AbstractVector, mag_sel::AbstractVector; weights=nothing)
    if weights === nothing
        weights = ones(Float64, length(mag_sel))
    end
    @assert length(weights) == length(mag_sel)

    sort_idx = sortperm(mag_sel)
    mag_sel_sorted = mag_sel[sort_idx]
    weight_axis = cumsum(weights[sort_idx]) ./ sum(weights)
    weight_axis[1] = 0.0
    weight_axis[end] = 1.0

    target_quantiles = range(0.0, 1.0, length=15)
    itp = linear_interpolation(weight_axis, mag_sel_sorted, extrapolation_bc = Flat())
    x_bins = unique(itp.(target_quantiles))

    valid_all = filter(!isnan, mag_all)
    lo, hi = minimum(valid_all), maximum(valid_all)
    if x_bins[end] < hi
        push!(x_bins, hi + 1.0)
    end
    if x_bins[1] > lo
        pushfirst!(x_bins, lo - 1.0)
    end

    n_bins = length(x_bins) - 1
    hist_sel = zeros(Float64, n_bins)
    hist_all = zeros(Float64, n_bins)

    for (val, w) in zip(mag_sel, weights)
        if !isnan(val)
            for i in 1:n_bins
                if (i == n_bins && val >= x_bins[i] && val <= x_bins[i+1]) || (val >= x_bins[i] && val < x_bins[i+1])
                    hist_sel[i] += w
                    break
                end
            end
        end
    end

    for val in mag_all
        if !isnan(val)
            for i in 1:n_bins
                if (i == n_bins && val >= x_bins[i] && val <= x_bins[i+1]) || (val >= x_bins[i] && val < x_bins[i+1])
                    hist_all[i] += 1.0
                    break
                end
            end
        end
    end

    bin_widths = diff(x_bins)
    total_sel = sum(hist_sel)
    total_all = sum(hist_all)
    if total_sel > 0
        hist_sel ./= (total_sel .* bin_widths)
    end
    if total_all > 0
        hist_all ./= (total_all .* bin_widths)
    end

    return (x_bins, hist_sel, hist_all)
end

"""
    plot_fit(bin_mag, hist_sel, hist_all, func, name::String)

Generates magnitude biasing plots and outputs visualization data or PDF figure.
"""
function plot_fit(bin_mag::AbstractVector, hist_sel::AbstractVector, hist_all::AbstractVector, func, name::String)
    mags = range(minimum(bin_mag), maximum(bin_mag), length=400)
    hist_n = ratio(hist_sel, hist_all)
    fit_vals = func.(mags)
    return (mags=mags, hist_n=hist_n, fit_vals=fit_vals)
end

# ==============================================================================
# NWAY DRIVER & BAYESIAN MULTI-WAY MATCHING (from nway.md)
# ==============================================================================

"""
    make_errors_table_matrix(tables, merged_table, table_names, pos_errors, match_radius_deg)

Parses fixed positional errors (e.g. `"0.5"`) or column specifiers (`":Pos_error"`,
`":ra_err:dec_err"`, `":maj:min:pa"`) and returns `(errors, simple_errors)`.
"""
function make_errors_table_matrix(
    tables::Vector{<:DataFrame},
    merged_table::DataFrame,
    table_names::Vector{String},
    pos_errors::Vector{String},
    match_radius_deg::Real
)
    symmetric = true
    rotated = false
    errors = Vector{Tuple{Vector{Float64}, Vector{Float64}, Vector{Float64}}}()
    n_rows = nrow(merged_table)

    for (ti, (tname, pos_err)) in enumerate(zip(table_names, pos_errors))
        if !startswith(pos_err, ":")
            val = parse(Float64, pos_err)
            if val > match_radius_deg * 3600.0
                @warn "Given separation error for '$tname' ($val\") > match radius!"
            end
            err_vec = fill(val, n_rows)
            push!(errors, (err_vec, err_vec, zeros(Float64, n_rows)))
            continue
        end

        keys = split(pos_err[2:end], ":")
        @assert length(keys) <= 3 "Invalid column specifier: $pos_err"

        if length(keys) == 3
            rotated = true
            in_ra  = Float64.(tables[ti][!, keys])
            in_dec = Float64.(tables[ti][!, keys])
            in_pa  = (Float64.(tables[ti][!, keys]) .- 90.0) .* (pi / 180.0)

            t_ra  = Float64.(merged_table[!, Symbol("$(tname)_$(keys)")])
            t_dec = Float64.(merged_table[!, Symbol("$(tname)_$(keys)")])
            t_pa  = (Float64.(merged_table[!, Symbol("$(tname)_$(keys)")]) .- 90.0) .* (pi / 180.0)

            in_ra, in_dec, _ = convert_from_ellipse(in_ra, in_dec, in_pa)
            t_ra, t_dec, t_rho = convert_from_ellipse(t_ra, t_dec, t_pa)
        elseif length(keys) == 2
            symmetric = false
            in_ra  = Float64.(tables[ti][!, keys])
            in_dec = Float64.(tables[ti][!, keys])

            t_ra  = Float64.(merged_table[!, Symbol("$(tname)_$(keys)")])
            t_dec = Float64.(merged_table[!, Symbol("$(tname)_$(keys)")])
            t_rho = zeros(Float64, n_rows)
        else
            in_ra  = Float64.(tables[ti][!, keys])
            in_dec = in_ra

            t_ra  = Float64.(merged_table[!, Symbol("$(tname)_$(keys)")])
            t_dec = t_ra
            t_rho = zeros(Float64, n_rows)
        end

        if minimum(in_ra) <= 0 || minimum(in_dec) <= 0
            @warn "Some separation errors in '$tname' are <= 0!"
        end
        push!(errors, (t_ra, t_dec, t_rho))
    end

    return errors, (!rotated) && symmetric
end

"""
    make_separation_table_matrix(prefix, table, table_names; suffix="")

Builds an N x N matrix of separation vectors from `merged_table` columns.
"""
function make_separation_table_matrix(
    table::DataFrame,
    table_names::Vector{String};
    suffix::String = ""
)
    n_cats = length(table_names)
    n_rows = nrow(table)
    seps = Matrix{Vector{Float64}}(undef, n_cats, n_cats)

    for ti in 1:n_cats, tj in 1:n_cats
        if ti < tj
            col_sym = Symbol("Separation_$(table_names[tj])_$(table_names[ti])$(suffix)")
            @assert hasproperty(table, col_sym) "Separation column '$col_sym' not found in merged table."
            seps[ti, tj] = Float64.(table[!, col_sym])
        else
            seps[ti, tj] = fill(NaN, n_rows)
        end
    end
    return seps
end

"""
    compute_source_densities(tables, sky_areas)

Computes all-sky extrapolated source densities `source_densities` and `source_densities_plus`
from catalog sizes and `sky_areas` (in square degrees).
"""
function compute_source_densities(tables::Vector{<:DataFrame}, sky_areas::Vector{<:Real})
    area_total = 4.0 * pi * (180.0 / pi)^2
    n_cats = length(tables)
    densities = Vector{Float64}(undef, n_cats)
    densities_plus = Vector{Float64}(undef, n_cats)

    for i in 1:n_cats
        n = nrow(tables[i])
        densities[i] = n / sky_areas[i] * area_total
        densities_plus[i] = (n + 1) / sky_areas[i] * area_total
    end
    densities_plus = densities
    return densities, densities_plus
end

"""
    correct_unrelated_associations!(log_bf, ncat, ncats, separations, separations_ra, separations_dec,
                                    errors, simple_errors, primary_id_col, primary_groups,
                                    source_densities, source_densities_plus)

Applies the NWAY correction for unrelated associations when `ncat <= ncats - 2`.
"""
function correct_unrelated_associations!(
    log_bf::Vector{Float64},
    ncat::Vector{Int},
    ncats::Int,
    separations::Matrix{Vector{Float64}},
    separations_ra,
    separations_dec,
    errors,
    simple_errors::Bool,
    primary_id_col::AbstractVector,
    primary_groups::Dict{Any, Vector{Int}},
    source_densities::Vector{Float64},
    source_densities_plus::Vector{Float64}
)
    candidates = findall(<=(ncats - 2), ncat)
    isempty(candidates) && return log_bf

    for i in candidates
        missing_cats = [k for k in 2:ncats if isnan(separations[1, k][i])]
        pid = primary_id_col[i]
        best_logpost = 0.0

        for j in primary_groups[pid]
            ncat[j] > 2 || continue
            augmented_cats = [k for k in missing_cats if !isnan(separations[1, k][j])]
            n_aug = length(augmented_cats)
            n_aug >= 2 || continue

            prior_j = source_densities[augmented_cats] / prod(source_densities_plus[augmented_cats])

            if simple_errors
                errs_sel = [Float64[errors[k][j]] for k in augmented_cats]
                seps_sel = Matrix{Vector{Float64}}(undef, n_aug, n_aug)
                for a in 1:n_aug, b in 1:n_aug
                    seps_sel[a, b] = a < b ? [separations[augmented_cats[a], augmented_cats[b]][j]] : [NaN]
                end
                log_bf_j = log_bf(seps_sel, errs_sel)
            else
                errs_sel = [([errors[k][j]], [errors[k][j]], [errors[k][j]]) for k in augmented_cats]
                seps_ra_sel = Matrix{Vector{Float64}}(undef, n_aug, n_aug)
                seps_dec_sel = Matrix{Vector{Float64}}(undef, n_aug, n_aug)
                for a in 1:n_aug, b in 1:n_aug
                    if a < b
                        seps_ra_sel[a, b]  = [separations_ra[augmented_cats[a], augmented_cats[b]][j]]
                        seps_dec_sel[a, b] = [separations_dec[augmented_cats[a], augmented_cats[b]][j]]
                    else
                        seps_ra_sel[a, b]  = [NaN]
                        seps_dec_sel[a, b] = [NaN]
                    end
                end
                log_bf_j = log_bf_elliptical(seps_ra_sel, seps_dec_sel, errs_sel)
            end

            logpost_j = unnormalised_log_posterior(prior_j, log_bf_j, n_aug)
            if logpost_j > best_logpost
                best_logpost = logpost_j
            end
        end

        if best_logpost > 0.0
            log_bf[i] += best_logpost
        end
    end
    return log_bf
end

"""
    compute_group_posteriors!(table, primary_id_col, primary_groups, prior, total_log_bf, ncat;
                              acceptable_prob=0.5)

Computes `p_single`, `p_any`, `p_i`, and `match_flag` across primary-ID groups.
"""
function compute_group_posteriors!(
    table::DataFrame,
    primary_id_col::AbstractVector,
    primary_groups::Dict{Any, Vector{Int}},
    prior::Vector{Float64},
    total_log_bf::Vector{Float64},
    ncat::Vector{Int};
    acceptable_prob::Float64 = 0.5
)
    n_rows = nrow(table)
    p_single = posterior.(prior, total_log_bf)
    log_post_weight = unnormalised_log_posterior.(prior, total_log_bf, ncat)

    p_any = zeros(Float64, n_rows)
    p_i = zeros(Float64, n_rows)
    match_flag = zeros(Int, n_rows)

    for (_, idxs) in primary_groups
        values = copy(log_post_weight[idxs])
        offset = maximum(values)
        bfsum = log10(sum(10.0 .^ (values .- offset))) + offset

        if length(values) > 1
            offset1 = maximum(values[2:end])
            bfsum1 = log10(sum(10.0 .^ (values[2:end] .- offset1))) + offset1
        else
            bfsum1 = 0.0
        end

        p_none = values
        group_p_any = 1.0 - 10.0^(p_none - bfsum)

        values = bfsum1
        group_p_i = 10.0 .^ (values .- bfsum1)
        group_p_i = 0.0

        p_any[idxs] .= group_p_any
        p_i[idxs] .= group_p_i

        best_val = maximum(group_p_i)
        flags = [val == best_val ? 1 : (val > acceptable_prob * best_val ? 2 : 0) for val in group_p_i]
        match_flag[idxs] .= flags
    end

    table[!, :p_single] = p_single
    table[!, :p_any] = p_any
    table[!, :p_i] = p_i
    table[!, :match_flag] = match_flag
    return table
end

"""
    run_nway(tables, table_names, pos_errors, sky_areas, radius_arcsec;
             prior_completeness=1.0, consider_unrelated_associations=true,
             mag_specs=[], mag_radius=nothing, mag_exclude_radius=nothing,
             mag_auto_minprob=0.9, acceptable_prob=0.5, min_prob=0.0,
             pairwise_errs=[], logger=SimpleNwayLogger())

End-to-end Julia translation of `nway.py`. Returns `(matched_df, header_dict)`.
"""
function run_nway(
    tables::Vector{<:DataFrame},
    table_names::Vector{String},
    pos_errors::Vector{String},
    sky_areas::Vector{<:Real},
    radius_arcsec::Real;
    prior_completeness::Union{Real, Vector{<:Real}} = 1.0,
    consider_unrelated_associations::Bool = true,
    mag_specs::Vector{Tuple{String, String, String}} = Tuple{String, String, String}[],
    mag_radius::Union{Nothing, Real} = nothing,
    mag_exclude_radius::Union{Nothing, Real} = nothing,
    mag_auto_minprob::Float64 = 0.9,
    acceptable_prob::Float64 = 0.5,
    min_prob::Float64 = 0.0,
    pairwise_errs::Vector = [],
    logger = SimpleNwayLogger()
)
    n_cats = length(tables)
    match_radius_deg = radius_arcsec / 3600.0
    source_densities, source_densities_plus = compute_source_densities(tables, sky_areas)

    comp_vec = if prior_completeness isa Real
        vcat([1.0], fill(Float64(prior_completeness)^(1.0 / (n_cats - 1)), n_cats - 1))
    else
        vcat([1.0], Float64.(prior_completeness))
    end

    # Check if errors are simple circular
    simple_errors_hint = all(e -> !startswith(e, ":") || length(split(e[2:end], ":")) == 1, pos_errors)

    raw_matches, table, match_header = match_multiple(
        tables, table_names, match_radius_deg;
        circular = simple_errors_hint,
        pairwise_errs = pairwise_errs,
        logger = logger
    )
    @assert nrow(table) > 0 "No matches found within $radius_arcsec arcsec."

    errors, simple_errors = make_errors_table_matrix(tables, table, table_names, pos_errors, match_radius_deg)
    if simple_errors
        errors = [e_ra for (e_ra, _, _) in errors]
    end

    separations = make_separation_table_matrix(table, table_names)
    separations_ra  = simple_errors ? nothing : make_separation_table_matrix(table, table_names; suffix="_ra")
    separations_dec = simple_errors ? nothing : make_separation_table_matrix(table, table_names; suffix="_dec")

    primary_id_key = get_tablekeys(tables, "ID", table_names)
    @assert length(unique(tables[!, primary_id_key])) == nrow(tables) "Duplicate IDs in primary catalog."
    merged_pid_sym = Symbol("$(table_names)_$(primary_id_key)")
    primary_id_col = table[!, merged_pid_sym]

    primary_groups = Dict{Any, Vector{Int}}()
    for (idx, pid) in enumerate(primary_id_col)
        push!(get!(primary_groups, pid, Int[]), idx)
    end

    n_rows = nrow(table)
    log_bf_vec = fill(NaN, n_rows)
    prior_vec = fill(NaN, n_rows)

    for case_idx in 0:(2^(n_cats - 1) - 1)
        table_mask = vcat([true], [((case_idx >> (ti - 1)) & 1) == 0 for ti in 1:(n_cats - 1)])
        mask = trues(n_rows)
        for i in 2:n_cats
            if table_mask[i]
                mask .&= .!isnan.(separations[1, i])
            else
                mask .&= isnan.(separations[1, i])
            end
        end
        any(mask) || continue

        sel_cats = findall(table_mask)
        n_sel = length(sel_cats)
        if simple_errors
            errs_sel = [errors[k][mask] for k in sel_cats]
            seps_sel = Matrix{Vector{Float64}}(undef, n_sel, n_sel)
            for a in 1:n_sel, b in 1:n_sel
                seps_sel[a, b] = a < b ? separations[sel_cats[a], sel_cats[b]][mask] : fill(NaN, count(mask))
            end
            log_bf_vec[mask] = log_bf(seps_sel, errs_sel)
        else
            errs_sel = [(errors[k][mask], errors[k][mask], errors[k][mask]) for k in sel_cats]
            seps_ra_sel = Matrix{Vector{Float64}}(undef, n_sel, n_sel)
            seps_dec_sel = Matrix{Vector{Float64}}(undef, n_sel, n_sel)
            for a in 1:n_sel, b in 1:n_sel
                if a < b
                    seps_ra_sel[a, b]  = separations_ra[sel_cats[a], sel_cats[b]][mask]
                    seps_dec_sel[a, b] = separations_dec[sel_cats[a], sel_cats[b]][mask]
                else
                    seps_ra_sel[a, b]  = fill(NaN, count(mask))
                    seps_dec_sel[a, b] = fill(NaN, count(mask))
                end
            end
            log_bf_vec[mask] = log_bf_elliptical(seps_ra_sel, seps_dec_sel, errs_sel)
        end

        prior_vec[mask] .= source_densities * prod(comp_vec[table_mask]) / prod(source_densities_plus[table_mask])
    end

    table[!, :dist_bayesfactor] = copy(log_bf_vec)
    ncat = Vector{Int}(table[!, :ncat])

    if consider_unrelated_associations
        correct_unrelated_associations!(
            log_bf_vec, ncat, n_cats, separations, separations_ra, separations_dec,
            errors, simple_errors, primary_id_col, primary_groups,
            source_densities, source_densities_plus
        )
        table[!, :dist_bayesfactor_corrected] = copy(log_bf_vec)
    end

    post = posterior.(prior_vec, log_bf_vec)
    table[!, :dist_post] = post

    # Magnitude biasing
    total_bias_log10 = zeros(Float64, n_rows)
    mag_excl = mag_exclude_radius === nothing ? mag_radius : mag_exclude_radius

    for (tname, cname, magfile) in mag_specs
        ti = findfirst(==(tname), table_names)
        @assert ti !== nothing "Unknown table '$tname' in mag_specs"
        mag_all = Float64.(tables[ti][!, cname])
        replace!(mag_all, -99.0 => NaN)
        mask_all = .!(isnan.(mag_all) .| isinf.(mag_all))
        res_idx = raw_matches[:, ti]
        res_defined = res_idx .> 0

        if magfile == "auto"
            if mag_radius !== nothing
                sel = (table[!, :Separation_max] .< mag_radius) .& res_defined
                sel_poss = (table[!, :Separation_max] .< mag_excl) .& res_defined
                sel_weights = ones(Float64, count(sel))
            else
                sel = (post .> mag_auto_minprob) .& res_defined
                sel_poss = (post .> 0.01) .& res_defined
                sel_weights = post[sel]
            end

            rows_sel = res_idx[sel]
            uniq_pos = unique(i -> rows_sel[i], eachindex(rows_sel))
            rows = rows_sel[uniq_pos]
            rows_weights = sel_weights[uniq_pos]

            mag_sel = mag_all[rows]
            valid_sel = .!(isnan.(mag_sel) .| isinf.(mag_sel))

            mask_others = copy(mask_all)
            mask_others[unique(res_idx[sel_poss])] .= false

            bins, hist_sel, hist_all = adaptive_histograms(
                mag_all[mask_others], mag_sel[valid_sel]; weights = rows_weights[valid_sel]
            )
        else
            # Expects 4-column whitespace-delimited file: lo hi selected others
            data = Matrix{Float64}(undef, 0, 4)
            open(magfile, "r") do io
                lines = filter(l -> !isempty(strip(l)) && !startswith(strip(l), "#"), readlines(io))
                data = reduce(vcat, [parse.(Float64, split(l))' for l in lines])
            end
            bins = vcat(data[:, 1], [data[end, 2]])
            hist_sel = data[:, 3]
            hist_all = data[:, 4]
        end

        func = fitfunc_histogram(bins, hist_sel, hist_all)
        merged_col = Float64.(table[!, Symbol("$(tname)_$(cname)")])
        replace!(merged_col, -99.0 => NaN)
        w = log10.(func.(merged_col))
        w[isnan.(w)] .= 0.0
        table[!, Symbol("bias_$(tname)_$(cname)")] = 10.0 .^ w
        total_bias_log10 .+= w
    end

    total_log_bf = log_bf_vec .+ total_bias_log10
    compute_group_posteriors!(
        table, primary_id_col, primary_groups, prior_vec, total_log_bf, ncat;
        acceptable_prob = acceptable_prob
    )

    if min_prob > 0.0
        table = table[table[!, :p_i] .>= min_prob, :]
    end

    match_header["COL_PRIM"] = string(merged_pid_sym)
    match_header["COLS_ERR"] = join(["$(t)_$(e)" for (t, e) in zip(table_names, pos_errors)], " ")

    return table, match_header
end

end # module NWayLib
