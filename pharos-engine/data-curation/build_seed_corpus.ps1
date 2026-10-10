param(
    [string]$DataRoot = (Split-Path -Parent $MyInvocation.MyCommand.Path),
    [string]$OutputPath = (Join-Path (Split-Path -Parent $MyInvocation.MyCommand.Path) 'seed_corpus.jsonl'),
    [int]$MaxSyntheticRows = 0
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Normalize-Text {
    param([string]$Text)
    if ([string]::IsNullOrWhiteSpace($Text)) { return '' }
    $clean = $Text -replace "`r|`n", ' '
    $clean = $clean.Trim()
    return [regex]::Replace($clean, '\s+', ' ')
}

function Write-JsonRecord {
    param(
        [hashtable]$Record,
        [string]$FilePath
    )

    $json = $Record | ConvertTo-Json -Compress -Depth 4
    Add-Content -Path $FilePath -Value $json -Encoding UTF8
}

function Add-Record {
    param(
        [string]$Source,
        [string]$License,
        [string]$Language,
        [string]$Text,
        [string]$TacticType,
        [string]$OutputPath
    )

    $script:GlobalId += 1
    $record = [ordered]@{
        id          = ('seed-{0:D8}' -f $script:GlobalId)
        source      = $Source
        license     = $License
        language    = $Language
        text        = $Text
        tactic_type = $TacticType
    }
    Write-JsonRecord -Record $record -FilePath $OutputPath
}

function Add-KaggleText {
    param(
        [string]$FilePath,
        [string]$Source,
        [string]$TacticType,
        [string]$OutputPath
    )

    if (-not (Test-Path -LiteralPath $FilePath)) {
        Write-Warning "Missing Kaggle file: $FilePath"
        return 0
    }

    $count = 0
    foreach ($line in (Get-Content -LiteralPath $FilePath -Encoding UTF8)) {
        $raw = Normalize-Text -Text ($line -replace '^\s*\d+\.\s*', '')
        if ([string]::IsNullOrWhiteSpace($raw)) { continue }

        Add-Record -Source $Source -License 'Kaggle-unknown-verify' -Language 'en' -Text $raw -TacticType $TacticType -OutputPath $OutputPath
        $count += 1
    }
    return $count
}

function Add-HinglishTsv {
    param(
        [string]$FilePath,
        [string]$Source,
        [string]$OutputPath,
        [bool]$IsSynthetic = $false,
        [int]$MaxRows = 0
    )

    if (-not (Test-Path -LiteralPath $FilePath)) {
        Write-Warning "Missing Hinglish file: $FilePath"
        return 0
    }

    $rows = Import-Csv -LiteralPath $FilePath -Delimiter "`t"
    $count = 0
    foreach ($row in $rows) {
        if ($IsSynthetic -and $MaxRows -gt 0 -and $count -ge $MaxRows) { break }

        $candidate = ''
        if ($null -ne $row.cs_query -and -not [string]::IsNullOrWhiteSpace($row.cs_query)) {
            $candidate = [string]$row.cs_query
        } elseif ($null -ne $row.en_query -and -not [string]::IsNullOrWhiteSpace($row.en_query)) {
            $candidate = [string]$row.en_query
        }

        $text = Normalize-Text -Text $candidate
        if ([string]::IsNullOrWhiteSpace($text)) { continue }

        Add-Record -Source $Source -License 'Unknown-verify' -Language 'hi-en' -Text $text -TacticType 'style_reference' -OutputPath $OutputPath
        $count += 1
    }
    return $count
}

function Add-CommonVoiceTsv {
    param(
        [string]$FilePath,
        [string]$Source,
        [string]$OutputPath
    )

    if (-not (Test-Path -LiteralPath $FilePath)) {
        Write-Warning "Missing Common Voice file: $FilePath"
        return 0
    }

    $rows = Import-Csv -LiteralPath $FilePath -Delimiter "`t"
    $count = 0
    foreach ($row in $rows) {
        $sentence = ''
        if ($null -ne $row.sentence) {
            $sentence = Normalize-Text -Text ([string]$row.sentence)
        }
        if ([string]::IsNullOrWhiteSpace($sentence)) { continue }

        Add-Record -Source $Source -License 'CC0-1.0' -Language 'hi' -Text $sentence -TacticType 'benign_baseline' -OutputPath $OutputPath
        $count += 1
    }
    return $count
}

$script:GlobalId = 0

$outputDir = Split-Path -Parent $OutputPath
if (-not [string]::IsNullOrWhiteSpace($outputDir) -and -not (Test-Path -LiteralPath $outputDir)) {
    New-Item -ItemType Directory -Path $outputDir | Out-Null
}

$tempOutputPath = "$OutputPath.tmp"
if (Test-Path -LiteralPath $tempOutputPath) {
    Remove-Item -LiteralPath $tempOutputPath -Force
}

# Ensure the temp file exists so all writers append to the same target.
New-Item -ItemType File -Path $tempOutputPath -Force | Out-Null

$kaggleScamFile = Join-Path $DataRoot 'scam-non-scam-kaggle\English_Scam.txt'
$kaggleBenignFile = Join-Path $DataRoot 'scam-non-scam-kaggle\English_NonScam.txt'

$hinglishHumanTrain = Join-Path $DataRoot 'hinglish-top-dataset\Human Annotated Data\train.tsv'
$hinglishHumanValidation = Join-Path $DataRoot 'hinglish-top-dataset\Human Annotated Data\validation.tsv'
$hinglishHumanTest = Join-Path $DataRoot 'hinglish-top-dataset\Human Annotated Data\test.tsv'
$hinglishSyntheticTrain = Join-Path $DataRoot 'hinglish-top-dataset\Synthetically Generated Data\train.tsv'

$cvHindiTrain = Join-Path $DataRoot '1781715680033-cv-corpus-26.0-2026-06-12-hi\cv-corpus-26.0-2026-06-12\hi\train.tsv'
$cvPunjabiTrain = Join-Path $DataRoot 'cv-corpus-26.0-2026-06-12-pa\cv-corpus-26.0-2026-06-12\pa\train.tsv'

$summary = [ordered]@{}

$summary['kaggle_scam_tactic_english_scam'] = Add-KaggleText -FilePath $kaggleScamFile -Source 'kaggle_scam_tactic_english' -TacticType 'scam' -OutputPath $tempOutputPath
$summary['kaggle_scam_tactic_english_non_scam'] = Add-KaggleText -FilePath $kaggleBenignFile -Source 'kaggle_scam_tactic_english' -TacticType 'non_scam' -OutputPath $tempOutputPath

$summary['hinglish_human_train'] = Add-HinglishTsv -FilePath $hinglishHumanTrain -Source 'hinglish_code_mixed_human' -OutputPath $tempOutputPath
$summary['hinglish_human_validation'] = Add-HinglishTsv -FilePath $hinglishHumanValidation -Source 'hinglish_code_mixed_human' -OutputPath $tempOutputPath
$summary['hinglish_human_test'] = Add-HinglishTsv -FilePath $hinglishHumanTest -Source 'hinglish_code_mixed_human' -OutputPath $tempOutputPath
$summary['hinglish_synthetic_train'] = Add-HinglishTsv -FilePath $hinglishSyntheticTrain -Source 'hinglish_code_mixed_synthetic' -OutputPath $tempOutputPath -IsSynthetic $true -MaxRows $MaxSyntheticRows

$summary['common_voice_hi_train'] = Add-CommonVoiceTsv -FilePath $cvHindiTrain -Source 'common_voice_hi' -OutputPath $tempOutputPath
$summary['common_voice_pa_train'] = Add-CommonVoiceTsv -FilePath $cvPunjabiTrain -Source 'common_voice_pa' -OutputPath $tempOutputPath

$total = ($summary.Values | Measure-Object -Sum).Sum

if (Test-Path -LiteralPath $OutputPath) {
    Remove-Item -LiteralPath $OutputPath -Force
}
Move-Item -LiteralPath $tempOutputPath -Destination $OutputPath -Force

Write-Output "Generated: $OutputPath"
Write-Output "Total records: $total"
Write-Output "Breakdown:"
$summary.GetEnumerator() | ForEach-Object { Write-Output ("  {0}: {1}" -f $_.Key, $_.Value) }
