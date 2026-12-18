param(
    [string[]]$Designs = @('direct','legacy','serial','pipe1','pipe2','pipe4'),
    [string]$Quartus = 'C:/intelFPGA_lite/21.1/quartus/bin64/quartus_sh.exe'
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$configs = @{
    direct = @{ Top = 'YOLO_DIRECT_LAYER'; Parameters = @{ EXTERNAL_MEMORY = 1 } }
    legacy = @{ Top = 'YOLO_WINOGRAD_LEGACY'; Parameters = @{ EXTERNAL_MEMORY = 1 } }
    serial = @{ Top = 'YOLO_WINOGRAD_FINAL'; Parameters = @{ LANES = 1; PIPELINED = 0 } }
    pipe1 = @{ Top = 'YOLO_WINOGRAD_FINAL'; Parameters = @{ LANES = 1; PIPELINED = 1 } }
    pipe2 = @{ Top = 'YOLO_WINOGRAD_FINAL'; Parameters = @{ LANES = 2; PIPELINED = 1 } }
    pipe4 = @{ Top = 'YOLO_WINOGRAD_FINAL'; Parameters = @{ LANES = 4; PIPELINED = 1 } }
}
$stage = Join-Path ([IO.Path]::GetTempPath()) ('winograd_sta_' + [guid]::NewGuid().ToString('N'))
Write-Output "Quartus working directory: $stage"
foreach ($name in $Designs) {
    if (!$configs.ContainsKey($name)) { throw "Unknown design: $name" }
    $config = $configs[$name]
    $top = $config.Top
    $work = Join-Path $stage $name
    $out = Join-Path $root "outputs/winograd_final/quartus/$name"
    New-Item -ItemType Directory -Force -Path $work,$out | Out-Null
    Copy-Item -LiteralPath (Join-Path $root "hardware/$top.v") -Destination $work
    Push-Location $work
    try {
        "PROJECT_REVISION = `"$name`"" | Set-Content "$name.qpf" -Encoding ASCII
        @(
            'set_global_assignment -name FAMILY "Cyclone IV E"'
            'set_global_assignment -name DEVICE EP4CE115F29C7'
            "set_global_assignment -name TOP_LEVEL_ENTITY $top"
            "set_global_assignment -name SYSTEMVERILOG_FILE $top.v"
            "set_global_assignment -name SDC_FILE $name.sdc"
            'set_global_assignment -name PROJECT_OUTPUT_DIRECTORY output_files'
            'set_global_assignment -name NUM_PARALLEL_PROCESSORS 4'
            'set_global_assignment -name SEED 1'
            'set_instance_assignment -name GLOBAL_SIGNAL "GLOBAL CLOCK" -to clk'
            foreach ($port in @('reset','start','busy','done','output_valid','output_channel*',
                    'output_address*','output_data*','feature_address*','feature_read*',
                    'weight_address*','weight_read*','bias_address*','bias_read*')) {
                "set_instance_assignment -name VIRTUAL_PIN ON -to $port"
            }
            foreach ($key in $config.Parameters.Keys) {
                "set_parameter -name $key $($config.Parameters[$key])"
            }
        ) | Set-Content "$name.qsf" -Encoding ASCII
        @(
            'create_clock -name clk -period 10.000 [get_ports {clk}]'
            'set_input_delay -clock clk 0.0 [get_ports {start feature_read* weight_read* bias_read*}]'
            'set_output_delay -clock clk 0.0 [all_outputs]'
            'set_false_path -from [get_ports {reset}]'
            'derive_clock_uncertainty'
        ) | Set-Content "$name.sdc" -Encoding ASCII
        & $Quartus --flow compile $name > (Join-Path $out 'compile.log')
        $result = $LASTEXITCODE
        Get-ChildItem output_files -Filter '*.rpt' -ErrorAction SilentlyContinue |
            Copy-Item -Destination $out
        if ($result -ne 0) { throw "Quartus $name failed ($result). See $out/compile.log" }
        Copy-Item -LiteralPath "$name.qpf","$name.qsf","$name.sdc" -Destination $out
        Write-Output "Quartus $name completed. Reports: $out"
    } finally {
        Pop-Location
    }
}
