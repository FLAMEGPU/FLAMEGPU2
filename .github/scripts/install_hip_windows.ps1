# Installs HIP using pip into the current python environment, and set env variables so HIP can be used
# Supports HIP >= 7.14
# Tarball based installations are also available (for >= 7.14), but are larger
# HIP 7.2.0 & 7.1.1 require an exe installation method, which is not (currently) implemented here.

# See (10.x): 
# See (7.14) : https://rocm.docs.amd.com/en/docs-7.14.0/install/rocm.html?fam=radeon&w=compute&gpu=rx-9070-gre&gfx=gfx1201&os=windows&windows-ver=11&i=pip 
# See (<= 7.2): https://www.amd.com/en/developer/resources/rocm-hub/hip-sdk.html?googsrc=ai-uk

## -------------------
## Constants
## -------------------

$HIP_PACKAGES_IN = @(
    "devel";
    "libraries";
    # "device-gfx1100";
    # "device-all";
)


## -------------------
## Select HIP version
## -------------------

# Get the hip version from the environment as env:hip.
$HIP_VERSION_FULL = $env:hip

# Validate HIP version, extracting components via regex
$hip_ver_matched = $HIP_VERSION_FULL -match "^(?<major>[1-9][0-9]*)\.(?<minor>[0-9]+)\.(?<patch>[0-9]+)$"
if(-not $hip_ver_matched){
    Write-Output "Invalid HIP version specified, <major>.<minor>.<patch> required. '$HIP_VERSION_FULL'."
    exit 1
}
$HIP_MAJOR=$Matches.major
$HIP_MINOR=$Matches.minor
$HIP_PATCH=$Matches.patch

# Error if HIP < 7.14 is requested

if([version]$HIP_VERSION_FULL -lt [version]"7.14"){
    Write-Output "HIP < 7.14 not implemented in install_hip_windows.ps1 (not available via pip). Requested '$HIP_VERSION_FULL'."
    exit 1
}

## ------------------------------------------------
## Ensure package names are appropriate for the HIP version
## ------------------------------------------------

$HIP_PACKAGES = ""
Foreach ($package in $HIP_PACKAGES_IN) {
    $HIP_PACKAGES += "$($package),"
}
# Remove any trailing, (by removing the last char if there are any)
$HIP_PACKAGES = "$($HIP_PACKAGES -replace '.$')"
echo "$($HIP_PACKAGES)"

## -----------------
## Prepare download
## -----------------

# Select the download link if known, otherwise have a guess.
$HIP_PIP_INDEX_URL="" # 7.14

if([version]$HIP_VERSION_FULL -ge [version]"10.0.0"){
    $HIP_PIP_INDEX_URL="https://stable.repo.amd.com/rocm/whl-next/"
} else {
    $HIP_PIP_INDEX_URL="https://repo.amd.com/rocm/whl-multi-arch/"
}

# Prepare the install command
$INSTALL_COMMAND="python -m pip install --index-url $($HIP_PIP_INDEX_URL) `"rocm[$($HIP_PACKAGES)]==$($HIP_VERSION_FULL)`""

## -------------------
## Install HIP via pip
## -------------------
Write-Output "Installing  $($HIP_VERSION_FULL) using pip from: $($HIP_PIP_INDEX_URL)"
Write-Output "$($INSTALL_COMMAND)"

Invoke-Expression $INSTALL_COMMAND

# Check the return status of the installation command
if (!$?) {
    Write-Output "Error: Installing HIP via PIP reported error. $($LASTEXITCODE)"
    exit 1
}

## -------------
## Env variables
## -------------

# rocm 7.14+ has rocm-sdk as a pyblion cli which can report pathes etc.
# Create links (assuming this works on windows)
rocm-sdk init
# Query rocm-sdk for paths, and convert \ to / to avoid quirks in some rocm cmake on windows
$ROCM_ROOT_PATH  = (rocm-sdk path --root).Trim() -replace '\\', '/'
$ROCM_BIN_PATH   = (rocm-sdk path --bin).Trim() -replace '\\', '/'
$ROCM_CMAKE_PATH = (rocm-sdk path --cmake).Trim() -replace '\\', '/'

$env:HIP_PATH = $ROCM_ROOT_PATH
$env:PATH = "$ROCM_BIN_PATH;$ROCM_ROOT_PATH/lib/llvm/bin/;$env:PATH"
$env:CMAKE_PREFIX_PATH = "$ROCM_CMAKE_PATH;$env:CMAKE_PREFIX_PATH"

Write-Output "HIP_PATH $($env:HIP_PATH)"

if (Test-Path "env:GITHUB_ACTIONS") {
    # Set paths for subsequent steps, using $env:CUDA_PATH
    echo "Adding HIP to HIP_PATH, PATH, CMAKE_PREFIX_PATH"
    echo "HIP_PATH=$env:HIP_PATH" | Out-File -FilePath $env:GITHUB_ENV -Encoding utf8 -Append
    echo "CMAKE_PREFIX_PATH=$ROCM_CMAKE_PATH" | Out-File -FilePath $env:GITHUB_ENV -Encoding utf8 -Append
    echo "$HIP_BIN_PATH" | Out-File -FilePath $env:GITHUB_PATH -Encoding utf8 -Append
    echo "$ROCM_ROOT_PATH/lib/llvm/bin/" | Out-File -FilePath $env:GITHUB_PATH -Encoding utf8 -Append
}
