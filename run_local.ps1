param([Parameter(Mandatory=$true, Position=0)][string]$Script,
      [Parameter(ValueFromRemainingArguments=$true)][string[]]$ScriptArgs)
# An embedded Python can omit the script directory from sys.path.
$runtime = $env:JAN_LILI_PYTHON
if (!$runtime) { $runtime = "python" }
Push-Location $PSScriptRoot
try {
    & $runtime -c "import os,runpy,sys;sys.path.insert(0,os.getcwd());sys.argv=sys.argv[1:];runpy.run_path(sys.argv[0],run_name='__main__')" $Script @ScriptArgs
    $code = $LASTEXITCODE
} finally {
    Pop-Location
}
exit $code
