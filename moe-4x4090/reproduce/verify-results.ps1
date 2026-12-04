# PowerShell 7. Recompute the published service and layer measurements without a GPU.
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$raw = Join-Path $root 'raw'
$data = Join-Path $raw 'data'
function ReadJson($file) { Get-Content -Raw -Encoding utf8 -LiteralPath $file | ConvertFrom-Json -Depth 80 }
function Require($ok, $message) { if (-not $ok) { throw $message } }
function Digest($file) { (Get-FileHash -Algorithm SHA256 -LiteralPath $file).Hash.ToLowerInvariant() }
function Quantile($values, [double]$q) {
    $sorted = @($values | Sort-Object)
    $index = ($sorted.Count - 1) * $q
    $lo = [int][math]::Floor($index)
    $hi = [int][math]::Ceiling($index)
    $sorted[$lo] + ($sorted[$hi] - $sorted[$lo]) * ($index - $lo)
}
$manifest = Import-Csv -LiteralPath "$root/published-files.tsv" -Delimiter ([char]9)
foreach ($row in $manifest) {
    Require ((Digest "$root/$($row.path)") -eq $row.sha256) "Hash mismatch $($row.path)"
}
"Verified $($manifest.Count) published files by SHA-256"
foreach ($split in 'H1','H2') {
    $frozen = ReadJson "$data/frozen-$split.json"
    $saved = ReadJson "$data/confirmed-$split.json"
    $expected = @(ReadJson "$data/tokens-$split.json")
    Require ((Digest "$data/tokens-$split.json") -eq $frozen.input_sha256) "$split inputs"
    foreach ($item in $frozen.script_sha.PSObject.Properties) {
        Require ((Digest "$raw/$($item.Name)") -eq $item.Value) "$split source $($item.Name)"
    }
    $status = @(Get-Content -LiteralPath "$data/$split-status.jsonl" | ForEach-Object { $_ | ConvertFrom-Json })
    $starts = @($status | Where-Object state -eq start)
    $ends = @($status | Where-Object state -eq end)
    Require ($starts.Count -eq 15 -and $ends.Count -eq 15 -and @($ends | Where-Object rc -ne 0).Count -eq 0) "$split service status"
    Require (@($starts | Where-Object frozen_sha -ne (Digest "$data/frozen-$split.json")).Count -eq 0) "$split frozen specification"
    $throughput = @{}
    $p95 = @{}
    $count = 0
    foreach ($arm in 'A','B','W') {
        $throughput[$arm] = @()
        $p95[$arm] = @()
        foreach ($round in 0..4) {
            $tag = "$split-$round-$arm"
            $service = ReadJson "$data/service-$tag.json"
            Require ($service.client_ok -and -not $service.remaining) "$tag shutdown"
            $cycles = @(Get-ChildItem -LiteralPath $data -Filter "replay-$tag-$split-main-mixed-*.json")
            Require ($cycles.Count -eq 3) "$tag missing cycle"
            $elapsed = 0.0
            $tokens = 0
            $delays = [Collections.Generic.List[double]]::new()
            foreach ($file in $cycles) {
                $cycle = ReadJson $file.FullName
                Require ($cycle.rows.Count -eq $expected.Count) "$tag request count"
                foreach ($i in 0..($expected.Count-1)) {
                    $row = $cycle.rows[$i]
                    $ref = $expected[$i]
                    Require ($row.success -and $row.id -ceq $ref.id -and $row.input -eq [math]::Min(512,$ref.tokens.Count) -and $row.output_ids.Count -eq 8) "$tag request $i"
                    $tokens += $row.input + $row.output_ids.Count
                    $delays.Add($row.first_s * 1000)
                    $count++
                }
                $elapsed += $cycle.elapsed_s
            }
            $tps = $tokens / $elapsed
            $latency = Quantile $delays 0.95
            Require ([math]::Abs($tps - $saved.rounds.$arm[$round].tps) -lt 1e-7) "$tag token/s"
            Require ([math]::Abs($latency - $saved.rounds.$arm[$round].p95_ms) -lt 1e-7) "$tag P95"
            $throughput[$arm] += $tps
            $p95[$arm] += $latency
        }
    }
    $best = if ((Quantile $throughput.A 0.5) -ge (Quantile $throughput.B 0.5)) { 'A' } else { 'B' }
    $gain = (Quantile $throughput.W 0.5) / (Quantile $throughput[$best] 0.5) - 1
    $wins = @(0..4 | Where-Object { $throughput.W[$_] -gt $throughput[$best][$_] }).Count
    Require ($best -eq $saved.best -and $wins -eq $saved.paired_wins -and [math]::Abs($gain - $saved.relative_throughput) -lt 1e-9) "$split summary"
    "{0}: {1} successful requests; W vs {2}: {3:P2}, {4}/5 wins, median round TTFT P95 {5:F2} -> {6:F2} ms" -f $split,$count,$best,$gain,$wins,(Quantile $p95[$best] 0.5),(Quantile $p95.W 0.5)
}
Require ((Digest "$raw/full-experts/vllm/model_executor/layers/fused_moe/experts/replicate_tree.py") -eq (Digest "$raw/replicate_tree.py")) 'H2 executed kernel identity'
$layer = ReadJson "$data/source-cap-paired-summary.json"
$all = @(foreach ($rank in 0..3) { ReadJson "$data/source-cap-paired-r$rank.json" })
Require ($all.Count -eq 160 -and ($all | Measure-Object -Sum elements).Sum -eq $layer.elements -and ($all | Measure-Object -Sum wrong).Sum -eq 0) 'Four-rank numerical checks'
$rank0 = @(ReadJson "$data/source-cap-paired-r0.json")
foreach ($shape in $layer.per_shape) {
    $pairs = @($rank0 | Where-Object { $_.a -eq $shape.shape[0] -and $_.b -eq $shape.shape[1] -and $_.skew -eq $shape.skew })
    $old = Quantile $pairs.old_ms 0.5
    $new = Quantile $pairs.new_ms 0.5
    Require ($pairs.Count -eq 5 -and [math]::Abs($old-$shape.old_ms) -lt 1e-9 -and [math]::Abs($new-$shape.new_ms) -lt 1e-9 -and @($pairs | Where-Object { $_.new_ms -lt $_.old_ms }).Count -eq $shape.paired_wins) 'Paired layer measurements'
}
"Layer: verified all 8 timing comparisons; $($layer.elements) elements, 0 differences"
