# Free IEM ASOS/METAR archive pull for international Polymarket stations, Nov 25 - Dec 25 2026. Slow, polite.
import subprocess, time, os, sys
STNS = sys.argv[1].split(',')
os.makedirs('metar', exist_ok=True)
for s in STNS:
    fn = f'metar/{s}.csv'
    if os.path.exists(fn) and os.path.getsize(fn) > 200: print('have', s); continue
    for attempt in range(6):
        url = (f'https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?station={s}&data=metar&year1=2026&month1=11&day1=25'
               f'&year2=2026&month2=12&day2=25&tz=UTC&format=onlycomma&latlon=yes&missing=M&trace=T&direct=no&report_type=3&report_type=4')
        out = subprocess.run(['curl','-s','--compressed','--max-time','120',url], capture_output=True).stdout
        if out.startswith(b'station,'):
            open(fn,'wb').write(out); print('ok', s, out.count(b'\n'), flush=True); break
        print('retry', s, out[:80], flush=True); time.sleep(30 + 30*attempt)
    time.sleep(12)
print('done')
