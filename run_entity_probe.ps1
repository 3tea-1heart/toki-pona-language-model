param([Parameter(Mandatory=$true)][string]$OutDir)
$ErrorActionPreference = "Stop"
Push-Location $PSScriptRoot
try {
    if (Test-Path -LiteralPath $OutDir) { throw "Use a new output directory" }
    New-Item -ItemType Directory -Path $OutDir | Out-Null
    foreach ($seed in 41,42,43) {
        foreach ($arm in "char","bound") {
            $run = Join-Path $OutDir "$arm-$seed"
            & .\run_local.ps1 train.py --mode mix --device cuda --steps 100 --seed $seed --names $arm --fixed-train-shape --out $run
            if ($LASTEXITCODE -ne 0) { throw "Training failed: $arm $seed" }
            $checkpoint = Join-Path $run 'last.pt'
            & .\run_local.ps1 benchmark.py $checkpoint --device cuda --out (Join-Path $run 'bench.json')
            if ($LASTEXITCODE -ne 0) { throw "Evaluation failed: $arm $seed" }
            if ($arm -eq "bound") {
                & .\run_local.ps1 benchmark.py $checkpoint --device cuda --reverse-slots --out (Join-Path $run 'reverse.json')
                if ($LASTEXITCODE -ne 0) { throw "Reversed evaluation failed: $seed" }
            }
        }
    }
} finally {
    Pop-Location
}
