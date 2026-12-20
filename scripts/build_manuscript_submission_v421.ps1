$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
$target = Join-Path $projectRoot "MANUSCRIPT_SUBMISSION_V421"
New-Item -ItemType Directory -Path $target -Force | Out-Null

$sourceTex = Join-Path $projectRoot "IonRad_Inference_Paper.tex"
$targetTex = Join-Path $target "IonRad_Inference_Paper.tex"
$text = [System.IO.File]::ReadAllText($sourceTex, [System.Text.Encoding]::UTF8)
$text = $text.Replace(
    "runs/ionrad_v3_20260910/conditional_hardness_v421/conditional_hardness_information_v421.png",
    "fig1_conditional_hardness_v421.png"
)
$text = $text.Replace(
    "runs/ionrad_v3_20260910/exact_population_v4191/oh12_logNO_association_diagnostic_v4191.png",
    "fig2_ohno_selection_v4191.png"
)
[System.IO.File]::WriteAllText(
    $targetTex,
    $text,
    [System.Text.UTF8Encoding]::new($false)
)

Copy-Item -LiteralPath (
    Join-Path $projectRoot "runs/ionrad_v3_20260910/conditional_hardness_v421/conditional_hardness_information_v421.png"
) -Destination (Join-Path $target "fig1_conditional_hardness_v421.png") -Force
Copy-Item -LiteralPath (
    Join-Path $projectRoot "runs/ionrad_v3_20260910/exact_population_v4191/oh12_logNO_association_diagnostic_v4191.png"
) -Destination (Join-Path $target "fig2_ohno_selection_v4191.png") -Force

Get-ChildItem -LiteralPath $target | Select-Object Name, Length, LastWriteTime
