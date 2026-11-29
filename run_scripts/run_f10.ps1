# 11/20 downstream for F10 OID (tools/f10_oid.py -> topk u70LF<lam>, bagnbLF<lam>):
# remap M5 -> mix -> oid_bayes C50 (+K20) -> rot5 A and B seeds 0-3. ASCII only.
#   powershell -File run_scripts\run_f10.ps1 [-vars "LW,L0,LR"]
param([string]$vars = "LF10")
$py = "python"
$P = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $P
$env:PYTHONIOENCODING = "utf-8"
New-Item -ItemType Directory -Force work\idea | Out-Null

foreach ($X in $vars.Split(",")) {
  & $py tools\oidnn_remap.py --kappa 5 --suffix M5 --names "u70$X,bagnb$X" *> "work\idea\remap_$X.log"
  if ($LASTEXITCODE -ne 0) { "remap $X failed"; continue }
  & $py tools\oid_mix.py "results/oidnn/oidnn_u70${X}M5_e1_k70.npz" "results/oidnn/oidnn_bagnb${X}M5_e1_k100.npz" "results/oidnn/nnu70${X}M5_mix70_e1.npz" *> "work\idea\mix_$X.log"
  if ($LASTEXITCODE -ne 0) { "mix $X failed"; continue }
  "remap+mix $X done"
  powershell -NoProfile -File run_scripts\run_idea.ps1 -flags "--topk u70$X,bagnb$X" -atag C50 -btag C50K20 -tag "u70${X}M5" -ktag "bagnb${X}M5" -aname "C50f$X" -bname "C50K20f$X"
  "$X all done"
}

