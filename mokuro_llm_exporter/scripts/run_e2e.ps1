<#
.SYNOPSIS
mokuro LLM Exporter E2E実行スクリプト

.DESCRIPTION
入力（ZIP/フォルダ/.mokuro）からLLM用のblocks.jsonlを生成するパイプラインを実行します。

.PARAMETER Input
入力パス（巻フォルダ / zip / cbz / .mokuro）

.PARAMETER OutRoot
出力ルートディレクトリ

.PARAMETER WorkRoot
作業ルートディレクトリ

.EXAMPLE
.\run_e2e.ps1 -Input "D:\manga\vol01.zip" -OutRoot "D:\out" -WorkRoot "D:\work"
#>

param(
    [Parameter(Mandatory = $true)]
    [string]$Input,
    
    [Parameter(Mandatory = $true)]
    [string]$OutRoot,
    
    [Parameter(Mandatory = $true)]
    [string]$WorkRoot
)

# プロジェクトルートを取得
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$projectRoot = Split-Path -Parent $scriptDir

# venv有効化（mokuro_envのvenvを使用）
$venvPath = "D:\ocr_stack\mokuro_env\.venv\Scripts\Activate.ps1"
if (Test-Path $venvPath) {
    & $venvPath
}
else {
    Write-Error "venv not found: $venvPath"
    exit 1
}

# pipeline.pyを実行
$pipelinePy = Join-Path $projectRoot "pipeline.py"
$pyArgs = @(
    $pipelinePy,
    "--input", $Input,
    "--out_root", $OutRoot,
    "--work_root", $WorkRoot,
    "--write_crops",
    "--write_overlay"
)
& python $pyArgs
