# Builds the documentation site with Documenter:
#
#     julia --project=docs -e 'using Pkg; Pkg.instantiate()'
#     julia --project=docs docs/make.jl
#
# The result is docs/build. On GitHub (.github/workflows/docs.yml) it is
# also pushed to the branch gh-pages: `dev` for main, `v<version>` and
# `stable` for a tag.
#
# The documents stay where they are, docs/*.md, written to be read as plain
# files and on GitHub. The site's source, docs/_stage, is made here: those
# files, with the names of other documents turned into links, and the two
# pages of docs/site that exist only for the site.

using Documenter
using lLLM

const DOCS   = @__DIR__
const STAGE  = joinpath(DOCS, "_stage")
const GITHUB = "https://github.com/JBlaschke/lLLM.jl"

# title in the menu => file of docs/
const USING = [
    "User guide" => "guide.md", "The compiled lllm" => "app.md",
    "The lllm serve protocol" => "protocol.md"
]
const DEVELOPMENT = [
    "Architecture" => "architecture.md",
    "Measurements" => "measurements.md", "Plan" => "plan.md"
]
const COPIED = last.([USING; DEVELOPMENT])

# files that are named in the documents but are not pages of the site
const ELSEWHERE = [
    "docs/implementation.md", "bench/README.md", "AGENTS.md", "README.md"
]

function link(name)
    file = chopprefix(name, "docs/")
    file in COPIED && return "[`$name`]($file)"
    name in ELSEWHERE && return "[`$name`]($GITHUB/blob/main/$name)"
    return "`$name`"
end

# `docs/guide.md` becomes a link, outside code blocks
function with_links(text)
    fenced = false
    lines  = map(split(text, '\n')) do line
        startswith(lstrip(line), "```") && (fenced = !fenced)
        (fenced || startswith(line, "    ")) && return line
        return replace(line, r"`([A-Za-z/]+\.md)`" => s -> link(s[2:end - 1]))
    end
    return join(lines, '\n')
end

# the "Edit on GitHub" link of a page: its real file, not the staged one
meta(path) = "```@meta\nEditURL = \"../$path\"\n```\n\n"

function stage()
    rm(STAGE; recursive = true, force = true)
    mkpath(STAGE)
    for file in COPIED
        text = read(joinpath(DOCS, file), String)
        write(joinpath(STAGE, file), meta(file) * with_links(text))
    end
    for file in readdir(joinpath(DOCS, "site"))
        text = read(joinpath(DOCS, "site", file), String)
        write(joinpath(STAGE, file), meta("site/$file") * text)
    end
    return nothing
end

stage()

makedocs(
    sitename = "lLLM.jl", modules = [lLLM], authors = "Johannes Blaschke",
    root = DOCS, source = "_stage", build = "build",
    checkdocs = :exports, doctest = false,
    format = Documenter.HTML(
        prettyurls = get(ENV, "CI", "") == "true", edit_link = "main",
        # measurements.md is one long page of tables
        size_threshold_warn = 300 * 2^10, size_threshold = 600 * 2^10
    ),
    pages = [
        "Home" => "index.md",
        "Using lLLM" => [USING; "Library reference" => "api.md"],
        "Development" => DEVELOPMENT
    ]
)

deploydocs(
    repo = "github.com/JBlaschke/lLLM.jl.git", devbranch = "main",
    push_preview = false
)
