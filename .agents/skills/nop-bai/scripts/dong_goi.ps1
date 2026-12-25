# Đóng gói Du_an thành "Nhom XX.zip" theo quy định nộp bài trên Google Classroom.
# Cấu trúc zip:  Nhom XX/{README.md, BANG_PHAN_CONG.md, requirements.txt, Du_an/...}
# Thư mục tạm ở %TEMP% (xóa sau khi nén) – không tạo gì trong thư mục dự án.
param(
    [string]$Nhom = "04",
    [string]$OutDir = (Join-Path $env:USERPROFILE "Downloads")
)
$ErrorActionPreference = "Stop"
$root = Resolve-Path (Join-Path $PSScriptRoot "..\..\..\..")
$duAn = Join-Path $root "Du_an"
$ten = "Nhom $Nhom"
$stage = Join-Path $env:TEMP "dong_goi_ml\$ten"

# Không đưa vào zip: dữ liệu tái tạo được, cache
$boQua = @("mnist_prepared.npz", "__pycache__", ".ipynb_checkpoints", "openml")

if (Test-Path (Split-Path $stage)) { Remove-Item (Split-Path $stage) -Recurse -Force }
New-Item -ItemType Directory $stage -Force | Out-Null

Get-ChildItem $duAn -Recurse -File | Where-Object {
    $rel = $_.FullName.Substring($duAn.Length)
    -not ($boQua | Where-Object { $rel -like "*\$_*" })
} | ForEach-Object {
    $rel = $_.FullName.Substring($duAn.Length + 1)
    # README và bảng phân công đặt ở cấp trên cùng cho giảng viên dễ thấy
    $dich = if ($rel -in @("README.md", "BANG_PHAN_CONG.md")) { Join-Path $stage $rel } else { Join-Path $stage "Du_an\$rel" }
    New-Item -ItemType Directory (Split-Path $dich) -Force | Out-Null
    Copy-Item $_.FullName $dich
}
Copy-Item (Join-Path $root "requirements.txt") $stage

# Cảnh báo những chỗ còn thiếu
$canhBao = @()
$bang = Join-Path $stage "BANG_PHAN_CONG.md"
if (-not (Test-Path $bang)) { $canhBao += "Thiếu BANG_PHAN_CONG.md" }
elseif (Select-String -Path $bang -Pattern "\(điền\)" -Quiet) { $canhBao += "BANG_PHAN_CONG.md còn ô '(điền)' – nhật ký đóng góp chưa đủ" }
if (-not (Select-String -Path (Join-Path $stage "README.md") -Pattern "AI" -Quiet)) { $canhBao += "README chưa khai báo phạm vi dùng AI" }

New-Item -ItemType Directory $OutDir -Force | Out-Null
$zip = Join-Path $OutDir "$ten.zip"
Compress-Archive -Path $stage -DestinationPath $zip -Force
Remove-Item (Split-Path $stage) -Recurse -Force

Write-Output "ZIP: $zip ($([math]::Round((Get-Item $zip).Length / 1MB, 1)) MB)"
Add-Type -AssemblyName System.IO.Compression.FileSystem
[System.IO.Compression.ZipFile]::OpenRead($zip).Entries | ForEach-Object { "  " + $_.FullName }
if ($canhBao) { $canhBao | ForEach-Object { Write-Output "CẢNH BÁO: $_" } }
