# Build: julia --project=docs -e 'using Pkg; Pkg.instantiate()'; julia --project=docs docs/make.jl
using Documenter, DynamicRelaxationTools

makedocs(;
    sitename = "DynamicRelaxationTools.jl",
    modules  = [DynamicRelaxationTools],
    authors  = "Thibault Duretz",
    # source links need a git checkout (CI); a plain local folder builds without them
    (isdir(joinpath(@__DIR__, "..", ".git")) ? (; repo=Remotes.GitHub("tduretz", "DynamicRelaxationTools.jl")) : (; remotes=nothing))...,
    format   = Documenter.HTML(; prettyurls=get(ENV, "CI", "false") == "true", edit_link="main",
                               repolink="https://github.com/tduretz/DynamicRelaxationTools.jl"),
    pages    = ["Home"       => "index.md",
                "User guide" => "guide.md",
                "Method"     => "method.md",
                "Validation" => "validation.md",
                "API"        => ["api.md", "api_solvers.md"]],
)

get(ENV, "CI", "false") == "true" &&
    deploydocs(; repo="github.com/tduretz/DynamicRelaxationTools.jl.git", devbranch="main", push_preview=true)
