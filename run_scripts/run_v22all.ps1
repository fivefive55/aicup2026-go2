powershell -NoProfile -File run_scripts\run_idea.ps1 -flags "--topk u70LM1,bagnbLM1 --val-mix 0.35" -atag C50V35 -btag C50K20V35 -tag u70LM1M5 -ktag bagnbLM1M5 -odir work/v22o
powershell -NoProfile -File run_scripts\run_v22.ps1
