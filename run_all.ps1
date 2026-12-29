# Launch all 7 standalone Streamlit apps simultaneously on ports 8501-8507
# Press Ctrl+C in this window or run the printed Stop-Process command to stop them.

$apps = @(
    @{ Name = "PDF RAG Assistant"; File = "streamlit_rag_frontend.py";       Port = 8501 },
    @{ Name = "MCP Agent";         File = "streamlit_frontend_mcp.py";       Port = 8502 },
    @{ Name = "Tool Agent";        File = "streamlit_frontend_tool.py";      Port = 8503 },
    @{ Name = "SQLite Chat";       File = "streamlit_frontend_database.py";  Port = 8504 },
    @{ Name = "Threaded Chat";     File = "streamlit_frontend_threading.py"; Port = 8505 },
    @{ Name = "Streaming Chat";    File = "streamlit_frontend_streaming.py"; Port = 8506 },
    @{ Name = "Basic Chat";        File = "streamlit_frontend.py";           Port = 8507 }
)

$streamlit = Join-Path $PSScriptRoot "myenv\Scripts\streamlit.exe"
$procs = @()

foreach ($app in $apps) {
    $p = Start-Process -FilePath $streamlit `
        -ArgumentList "run", $app.File, "--server.port", $app.Port, "--server.headless", "true" `
        -WorkingDirectory $PSScriptRoot `
        -PassThru `
        -WindowStyle Minimized
    $procs += $p
    Write-Host ("Started {0,-18} -> http://localhost:{1}  (PID {2})" -f $app.Name, $app.Port, $p.Id) -ForegroundColor Cyan
}

$pidList = ($procs | ForEach-Object { $_.Id }) -join ","
Write-Host ""
Write-Host "To stop all 7 apps, run:" -ForegroundColor Yellow
Write-Host "Stop-Process -Id $pidList -Force" -ForegroundColor White
