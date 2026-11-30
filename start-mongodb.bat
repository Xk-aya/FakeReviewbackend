@echo off
chcp 65001 >nul
title MongoDB (dev)
echo Starting MongoDB... keep this window open while using the app.
echo Data: C:\Users\kassie\mongodb-data
echo.
"C:\Program Files\MongoDB\Server\8.2\bin\mongod.exe" --dbpath "C:\Users\kassie\mongodb-data" --port 27017 --bind_ip 127.0.0.1 --wiredTigerCacheSizeGB 0.25 --setParameter diagnosticDataCollectionEnabled=false
echo.
echo MongoDB stopped. Press any key to close.
pause >nul
