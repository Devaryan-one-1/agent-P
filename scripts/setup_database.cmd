@echo off
setlocal
pushd "%~dp0.." || exit /b 1

if not exist "node_modules\.bin\supabase.cmd" (
    >&2 echo Supabase CLI is missing. Run npm install from the project root.
    popd
    exit /b 1
)

call "node_modules\.bin\supabase.cmd" db push --remote
set "migration_status=%errorlevel%"
popd
exit /b %migration_status%
