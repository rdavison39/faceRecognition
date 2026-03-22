$SOURCE_ROOT = "C:\Users\ronal\Downloads\Sonya iCloud Photos"
$OUTPUT_ROOT = Join-Path $SOURCE_ROOT "output"

# Mapping: list file -> destination folder
$jobs = @(
    @{ List = "faces_single.txt"; Dest = "faces_single" },
    @{ List = "faces_group.txt";  Dest = "faces_group"  },
    @{ List = "no_faces.txt";     Dest = "no_faces"     }
)

foreach ($job in $jobs) {

    $listPath = Join-Path $OUTPUT_ROOT $job.List
    $destRoot = Join-Path $SOURCE_ROOT $job.Dest

    Write-Host ""
    Write-Host "======================================"
    Write-Host "Processing: $($job.List)"
    Write-Host "Destination: $destRoot"
    Write-Host "======================================"

    if (!(Test-Path $listPath)) {
        Write-Host "WARNING: List file not found: $listPath"
        continue
    }

    # Create destination root
    if (!(Test-Path $destRoot)) {
        New-Item -ItemType Directory -Path $destRoot | Out-Null
    }

    $count = 0
    $copied = 0
    $skipped = 0
    $missing = 0

    Get-Content $listPath | ForEach-Object {
        $fullPath = $_.Trim()
        $count++

        if (Test-Path $fullPath) {

            # Build relative path
            $relativePath = $fullPath.Substring($SOURCE_ROOT.Length).TrimStart("\")

            $destPath = Join-Path $destRoot $relativePath
            $destDir = Split-Path $destPath

            # Ensure directory exists
            if (!(Test-Path $destDir)) {
                New-Item -ItemType Directory -Path $destDir -Force | Out-Null
            }

            if (!(Test-Path $destPath)) {
                Copy-Item $fullPath -Destination $destPath
                $copied++
            } else {
                $skipped++
            }

        } else {
            Write-Host "MISSING: $fullPath"
            $missing++
        }

        if ($count % 500 -eq 0) {
            Write-Host "Processed: $count  Copied: $copied  Skipped: $skipped  Missing: $missing"
        }
    }

    Write-Host ""
    Write-Host "DONE: $($job.List)"
    Write-Host "  Total   : $count"
    Write-Host "  Copied  : $copied"
    Write-Host "  Skipped : $skipped"
    Write-Host "  Missing : $missing"
}

Write-Host ""
Write-Host "ALL JOBS COMPLETE."