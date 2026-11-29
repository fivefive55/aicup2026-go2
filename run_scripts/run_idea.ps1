# 11/19 generic: oid_bayes_r8.py with extra flags -> A (C50 + flags) and B (C50 + K20 + flags) oid files -> rot5 seeds 0-3. ASCII only.
#   powershell -File run_scripts\run_idea.ps1 -flags "--split-kd" -atag C50kd -btag C50K20kd
param([string]$flags, [string]$atag, [string]$btag, [string]$seeds = "0,1,2,3", [string]$tag = "u70LM5", [string]$ktag = "bagnbLM5", [string]$aname = "", [string]$bname = "", [switch]$skipoid, [string]$odir = "work/oid_r8/oidnn")
if (-not $aname) { $aname = $atag }
if (-not $bname) { $bname = $btag }
foreach ($nm in @($aname, $bname)) { if ($nm -in @("C50", "C50K20")) { "refuse: $nm would overwrite the v15 baseline rot5 files"; exit 1 } }
$py = "python"
$P = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $P
New-Item -ItemType Directory -Force work\idea | Out-Null
$base = "oid/oid_bayes_r8.py --outdir $odir --tag $tag --t 2 --kfull 20 --ktag $ktag --ks 70 --lowact --cand-kappa 50 $flags"
$ks = if ($skipoid) { @() } else { @("0", "20") }
$js = foreach ($k in $ks) {
  Start-Job -ScriptBlock {
    param($P, $py, $base, $k, $atag)
    Set-Location $P
    $env:PYTHONIOENCODING = "utf-8"; $env:OMP_NUM_THREADS = "4"; $env:OPENBLAS_NUM_THREADS = "4"; $env:MKL_NUM_THREADS = "4"
    & $py @($base.Split(" ", [StringSplitOptions]::RemoveEmptyEntries)) --k-oppid $k *> "work\idea\oid_${atag}_k$k.log"
  } -ArgumentList $P, $py, $base, $k, $atag
}
if ($js) { Wait-Job $js | Out-Null }
$o ="$odir/nnb_${tag}t2pikf20"
foreach ($f in @("${o}${atag}_mix70_e1.npz", "${o}${btag}_k70_lowact.npz")) { if (-not (Test-Path $f)) { "MISSING $f"; exit 1 } }
"oid done"
$A = "--feats e1,se,seopp,e2q,e2qh,oidb,meta --se results/se_e1_features.npz --e2q results/e2q_e2_features.npz --e2qh results/e2q_h_features.npz --C 0.01 --interact --meta results/meta_e1.npz --oidb-t 1 --oidb ${o}${atag}_mix70_e1.npz"
$kk = "${o}${btag}"
$B = "--feats e1,se,seopp,oidb --extra results/e1more_features.npz,results/lowact_features.npz --lowact 1 --lowact-train 1000 --se results/se_e1_features.npz,results/se_e1more_features.npz,results/se_lowact_features.npz --C 0.01 --interact --oidb-t 1 --oidb ${kk}_mix70_e1.npz,${kk}_k70_e1more.npz,${kk}_k70_lowact.npz"
$seedList = @($seeds.Split(",") | ForEach-Object { [int]$_ })   # not $S: PowerShell names are case-insensitive ($s below)
for ($i = 0; $i -lt $seedList.Count; $i += 2) {
  $grp = $seedList[$i..([Math]::Min($i + 1, $seedList.Count - 1))]
  $js = foreach ($s in $grp) {
    foreach ($j in @(@("A", $aname, $A), @("B", $bname, $B))) {
      $name = if ($s -eq 0) { "r5_$($j[0])_$($j[1])" } else { "r5_$($j[0])_$($j[1])_s$s" }
      Start-Job -ScriptBlock {
        param($P, $py, $a, $name, $s)
        Set-Location $P
        $env:PYTHONIOENCODING = "utf-8"; $env:OMP_NUM_THREADS = "3"; $env:OPENBLAS_NUM_THREADS = "3"; $env:MKL_NUM_THREADS = "3"
        & $py tools\e1_eval.py @($a.Split(" ", [StringSplitOptions]::RemoveEmptyEntries)) --rot5 --seed $s --save "work\oid_r8\$name.csv" *> "work\oid_r8\$name.log"
      } -ArgumentList $P, $py, $j[2], $name, $s
    }
  }
  Wait-Job $js | Out-Null
  "seeds $grp done"
}

