function find_most_recent_files(prefixes, strings, suffix="mt")
    # Initialize a dictionary to map each prefix to a tuple of (DateTime, full_string)
    # Starting with the earliest possible DateTime for comparison
    most_recent = fill((DateTime(1, 1, 1), ""), length(prefixes))
    datetime_format = "yyyy-mm-ddTHH:MM:SS.sss"

    for string in strings, (j, prefix) in enumerate(prefixes)
        # Skip any strings that don't start with prefix
        startswith(string, prefix) || continue

        # Extract the date-time part of the string, knowing it ends 3 characters from the end
        datetime_str = string[length(prefix)+2:end-(length(suffix)+1)]  # Adjusted to skip prefix and underscore

        length(datetime_str) != length(datetime_format) && continue

        # Parse the extracted string into a DateTime object
        datetime_obj = DateTime(datetime_str, datetime_format)

        # Check if this file is more recent than the current most recent for this prefix
        datetime_obj > most_recent[j][1] && (most_recent[j] = (datetime_obj, string))
    end

    # Extract the full strings from the tuples in the dictionary values
    map(x -> x[2], most_recent)
end

function read_file_to_matrix(filename::String)
    # Open the file for reading
    open(filename, "r") do io
        # Initialize an empty array to hold the data
        data = Float64[]

        # Number of columns, will be determined from the first data row
        ncols = 0

        # Read the rest of the file line by line
        for line in eachline(io)
            # Split the line
            row_str = split(line)

            # Convert string array to Float64 array and append to data
            row_float = parse.(Float64, row_str)

            # Determine the number of columns from the first row
            if ncols == 0
                ncols = length(row_float)
            end

            append!(data, row_float)
        end

        # Reshape the data into a matrix
        nrows = length(data) ÷ ncols
        matrix = reshape(data, ncols, nrows)'

        return matrix
    end
end


function Serialize(mset::MultiIndexSet, fname::String)
    mset_mat = reduce(vcat, vec(mset[j])' for j in 1:size(mset))
    @save fname mset_mat
end
function Deserialize_MultiIndexSet(fname::String)
    @load fname mset_mat
    MultiIndexSet(mset_mat)
end
function Serialize(map_opts::MParT.__MapOptions, fname::String)
    opts_str = String(string(map_opts))
    @save fname opts_str
end
function ParseOpt(key, s)
    ls = lowercase(s)
    key == "isCompact" && return ls == "1"
    for T in (Int, Bool, Float64)
        try
            return parse(T, ls)
        catch
        end
    end
    s == "inf" && return Inf
    s == "-inf" && return -Inf
    String(s)
end
function Deserialize_MapOptions(fname::String)
    @load fname opts_str
    function createOpt(x)
        r = split(x, " = ")
        Symbol(r[1]) => ParseOpt(r[1], r[2])
    end
    each_opt = map(createOpt, split(strip(opts_str), "\n"))
    MapOptions(; each_opt...)
end

function deserialize_map(dim, serialize_prefix; serialized_files=nothing, prefix="")
    if isnothing(serialized_files)
        mset_prefixes = ntuple(j -> prefix * "mset_$j", dim)
        prefixes = (mset_prefixes..., prefix * "map_opts", prefix * "trimap")
        all_files = readdir(serialize_prefix)
        serialized_files = find_most_recent_files(prefixes, all_files)
    end
    mset_files = serialized_files[1:end-2]
    map_opts_file = serialized_files[end-1]
    trimap_file = serialized_files[end]
    msets = map(fname -> Fix(Deserialize_MultiIndexSet(serialize_prefix * fname), true), mset_files)
    map_opts = Deserialize_MapOptions(serialize_prefix * map_opts_file)
    inDim, outDim, coeffs = DeserializeMap(serialize_prefix * trimap_file)
    trimap = TriangularMap(map(mset -> CreateComponent(mset, map_opts), msets))
    SetCoeffs(trimap, coeffs)
    trimap
end