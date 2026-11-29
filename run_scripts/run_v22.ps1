# v22 = v21 but validation OID tempered to match test confidence (oid_bayes_r8.py --val-mix 0.35 -> V35). 6 seeds. ASCII only.
#   powershell -File run_scripts\run_v22.ps1
$py = "python"
$P = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $P
$d = "submissions\v22"
New-Item -ItemType Directory -Force $d | Out-Null
$o = "work/v22o/nnb_u70LM1M5t2pikf20"
$A = "--feats e1,se,seopp,e2q,e2qh,oidb,meta --se results/se_e1_features.npz --e2q results/e2q_e2_features.npz --e2qh results/e2q_h_features.npz --C 0.01 --interact --meta results/meta_e1.npz --oidb-t 1 --oidb ${o}C50V35_mix70_e1.npz"
$kk = "${o}C50K20V35"
$B = "--feats e1,se,seopp,oidb --extra results/e1more_features.npz,results/lowact_features.npz --lowact 1 --lowact-train 1000 --se results/se_e1_features.npz,results/se_e1more_features.npz,results/se_lowact_features.npz --oidb-t 1 --C 0.01 --interact --oidb ${kk}_mix70_e1.npz,${kk}_k70_e1more.npz,${kk}_k70_lowact.npz"
foreach ($f in @("${o}C50V35_mix70_e1.npz", "${kk}_mix70_e1.npz", "${kk}_k70_e1more.npz", "${kk}_k70_lowact.npz")) { if (-not (Test-Path $f)) { "MISSING $f"; exit 1 } }
foreach ($grp in @(@(0, 1, 2), @(3, 4, 5))) {
  $js = foreach ($s in $grp) {
    foreach ($j in @(@("A", $A), @("B", $B))) {
      Start-Job -ScriptBlock {
        param($P, $py, $a, $s, $d, $v)
        Set-Location $P
        $env:PYTHONIOENCODING = "utf-8"; $env:OMP_NUM_THREADS = "2"; $env:OPENBLAS_NUM_THREADS = "2"; $env:MKL_NUM_THREADS = "2"
        & $py tools\e1_eval.py @($a.Split(" ", [StringSplitOptions]::RemoveEmptyEntries)) --seed $s --predict "$d\v22_${v}_s$s.csv" *> "$d\v22_${v}_s$s.log"
      } -ArgumentList $P, $py, $j[1], $s, $d, $j[0]
    }
  }
  Wait-Job $js | Out-Null
  "seeds $grp done"
}




