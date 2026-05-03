$env:KMP_DUPLICATE_LIB_OK="TRUE"
$env:PYTHONIOENCODING="utf-8"

Write-Host "=================================================="
Write-Host "  Starting AquaSAR Local Training Pipeline"
Write-Host "=================================================="

Write-Host "`n[1/3] Training SAR Baseline..."
& "C:\Users\rajtr\anaconda3\python.exe" train.py --modality sar --batch_size 2 --epochs 40 --no-wandb

Write-Host "`n[2/3] Training Optical Baseline..."
& "C:\Users\rajtr\anaconda3\python.exe" train.py --modality optical --batch_size 2 --epochs 40 --no-wandb

Write-Host "`n[3/3] Training Fusion Model..."
& "C:\Users\rajtr\anaconda3\python.exe" train.py --modality fusion --fusion_type early --batch_size 2 --epochs 40 --no-wandb

Write-Host "`n[4/4] Running Degradation Analysis..."
& "C:\Users\rajtr\anaconda3\python.exe" evaluation/evaluate.py --checkpoint outputs/checkpoints/fusion_early/best_model.pth --degradation

Write-Host "`n=================================================="
Write-Host "  ALL TRAINING AND EVALUATION COMPLETE!"
Write-Host "=================================================="
