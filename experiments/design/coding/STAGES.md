# Compute commands by stage

Extracted from PBS jobs. The snippets give compiler flags, arguments and shard counts. Use a separate scratch tree with the corresponding sources, prerequisites, logs, runtime and input files. The order here is alphabetical. Superseded attempts may appear alongside their replacements. Scheduler setup and output hashes are omitted. Set PBS_JOBID to a unique local run identifier outside PBS.

## lyreadjust

~~~bash
exe="${TMPDIR:-/tmp}/lyre-$PBS_JOBID.so"
g++ -O3 -std=c++17 -march=native -fPIC -shared shift/src/lyre.cpp -o "$exe"
pids=()
for ((i=0;i<10;i++));do ( python3 -Bu shift/src/lyrecorrect.py "$i" 10 "$exe" 0 ) & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0

~~~

## lyrealternate

~~~bash
exe="${TMPDIR:-/tmp}/lyre-$PBS_JOBID.so"
g++ -O3 -std=c++17 -march=native -fPIC -shared shift/src/lyre.cpp -o "$exe"
pids=()
for ((i=0;i<10;i++));do ( python3 -Bu shift/src/lyrealternate.py "$i" 10 "$exe" ) & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0

~~~

## lyreaudit

~~~bash
exe="${TMPDIR:-/tmp}/lyre-$PBS_JOBID.so"
g++ -O3 -std=c++17 -march=native -fPIC -shared shift/src/lyre.cpp -o "$exe"
python3 -Bu shift/src/lyreaudit.py "$exe"
~~~

## lyrebound

~~~bash
exe="${TMPDIR:-/tmp}/lyre-$PBS_JOBID"
g++ -O3 -std=c++17 -fsanitize=signed-integer-overflow -fno-sanitize-recover=all shift/src/atriumtight.cpp -o "$exe"
pids=()
for ((i=0;i<8;i++));do ( python3 -B shift/src/lyrebound.py "$i" 8 | "$exe" >results/shift/lyre-tight$i.csv ) & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## lyreclock

~~~bash
exe="${TMPDIR:-/tmp}/lyre-$PBS_JOBID.so"
g++ -O3 -std=c++17 -march=native -fPIC -shared shift/src/lyre.cpp -o "$exe"
pids=()
for ((i=0;i<10;i++));do ( python3 -Bu shift/src/lyreexact.py "$i" 10 "$exe" clock 04,08 clock ) & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## lyrectrl

~~~bash
exe="${TMPDIR:-/tmp}/lyre-$PBS_JOBID.so"
g++ -O3 -std=c++17 -march=native -fPIC -shared shift/src/lyre.cpp -o "$exe"
pids=()
for ((i=0;i<10;i++));do ( python3 -Bu shift/src/lyrecontrol.py "$i" 10 "$exe" ctrl   ) & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## lyrecycle

~~~bash
exe="${TMPDIR:-/tmp}/lyre-$PBS_JOBID.so"
g++ -O3 -std=c++17 -march=native -fPIC -shared shift/src/lyre.cpp -o "$exe"
pids=()
for ((i=0;i<10;i++));do ( python3 -Bu shift/src/lyreextra.py "$i" 10 "$exe" 0 ) & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0

~~~

## lyredev

~~~bash
exe="${TMPDIR:-/tmp}/lyre-$PBS_JOBID.so"
g++ -O3 -std=c++17 -march=native -fPIC -shared shift/src/lyre.cpp -o "$exe"
pids=()
for ((i=0;i<10;i++));do ( python3 -Bu shift/src/lyrepolish.py "$i" 10 "$exe" dev ) & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0

~~~

## lyreexact

~~~bash
exe="${TMPDIR:-/tmp}/lyre-$PBS_JOBID.so"
g++ -O3 -std=c++17 -march=native -fPIC -shared shift/src/lyre.cpp -o "$exe"
pids=()
for ((i=0;i<10;i++));do ( python3 -Bu shift/src/lyreexact.py "$i" 10 "$exe" exact 04,08  ) & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## lyreexternal

~~~bash
python3 -B shift/src/lyreoutsidefetch.py
~~~

## lyrefast

~~~bash
exe="${TMPDIR:-/tmp}/lyre-$PBS_JOBID.so"
g++ -O3 -std=c++17 -march=native -fPIC -shared shift/src/lyre.cpp -o "$exe"
pids=()
for ((i=0;i<10;i++));do ( python3 -Bu shift/src/lyrefast.py "$i" 10 "$exe" fast   ) & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## lyrefinal

~~~bash
exe="${TMPDIR:-/tmp}/lyre-$PBS_JOBID.so"
g++ -O3 -std=c++17 -march=native -fPIC -shared shift/src/lyre.cpp -o "$exe"
pids=()
for ((i=0;i<10;i++));do ( python3 -Bu shift/src/lyrepolish.py "$i" 10 "$exe" final ) & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0

~~~

## lyreheads

~~~bash
pids=()
for ((i=0;i<10;i++));do ( python3 -Bu shift/src/lyreheads.py "$i" 10 ) & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## lyrematched

~~~bash
exe="${TMPDIR:-/tmp}/lyre-$PBS_JOBID.so"
g++ -O3 -std=c++17 -march=native -fPIC -shared shift/src/lyre.cpp -o "$exe"
pids=()
for ((i=0;i<10;i++));do ( python3 -Bu shift/src/lyrematched.py "$i" 10 "$exe" ) & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0

~~~

## lyremin

~~~bash
pids=()
for ((i=0;i<10;i++));do ( python3 -Bu shift/src/lyremin.py "$i" 10 ) & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0

~~~

## lyrenet

~~~bash
pids=()
for ((i=0;i<10;i++));do ( python3 -Bu shift/src/lyrenet.py "$i" 10 net ) & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## lyrenew

~~~bash
python3 -B shift/src/lyrenewfetch.py
~~~

## lyrensp

~~~bash
pids=()
for ((i=0;i<10;i++));do ( python3 -Bu shift/src/lyrenet.py "$i" 10 nsp ) & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## lyreordered

~~~bash
pids=()
for ((i=0;i<10;i++));do ( python3 -Bu shift/src/lyreordered.py "$i" 10 ) & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0

~~~

## lyreother

~~~bash
exe="${TMPDIR:-/tmp}/lyre-$PBS_JOBID.so"
g++ -O3 -std=c++17 -march=native -fPIC -shared shift/src/lyre.cpp -o "$exe"
pids=()
for ((i=0;i<10;i++));do ( python3 -Bu shift/src/lyreextra.py "$i" 10 "$exe" 2 ) & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0

~~~

## lyreoutside

~~~bash
exe="${TMPDIR:-/tmp}/lyre-$PBS_JOBID.so"
g++ -O3 -std=c++17 -march=native -fPIC -shared shift/src/lyre.cpp -o "$exe"
pids=()
for ((i=0;i<10;i++));do ( python3 -Bu shift/src/lyreoutside.py "$i" 10 "$exe" ) & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0

~~~

## lyreperm

~~~bash
exe="${TMPDIR:-/tmp}/lyre-$PBS_JOBID.so"
g++ -O3 -std=c++17 -march=native -fPIC -shared shift/src/lyre.cpp -o "$exe"
pids=()
for ((i=0;i<10;i++));do ( python3 -Bu shift/src/lyreextra.py "$i" 10 "$exe" 1 ) & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0

~~~

## lyreprior

~~~bash
python3 -B shift/src/lyreprior.py
~~~

## lyrerecode

~~~bash
pids=()
for ((i=0;i<10;i++));do ( python3 -Bu shift/src/lyrerecode.py "$i" 10 ) & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## lyrereplay

~~~bash
for name in atrium-cert lyre-bound lyre-verify;do sha256sum --quiet -c results/shift/${name}out.sha256;done
python3 -B shift/src/lyrereplay.py 8 >results/shift/lyre-replay0.csv
~~~

## lyresource

~~~bash
python3 -Bu shift/src/lyrefetch.py
~~~

## lyrespeed

~~~bash
exe="${TMPDIR:-/tmp}/lyre-$PBS_JOBID.so"
g++ -O3 -std=c++17 -march=native -fPIC -shared shift/src/lyre.cpp -o "$exe"
pids=()
for ((i=0;i<10;i++));do ( python3 -Bu shift/src/lyrespeed.py "$i" 10 "$exe" speed 11,12  ) & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## lyreverify

~~~bash
exe="${TMPDIR:-/tmp}/lyre-$PBS_JOBID"
g++ -O3 -std=c++17 -fsanitize=signed-integer-overflow -fno-sanitize-recover=all shift/src/atriumverify.cpp -o "$exe"
pids=()
for ((i=0;i<8;i++));do ( python3 -B shift/src/lyrebound.py "$i" 8 verify | "$exe" 5825 >results/shift/lyre-check$i.csv ) & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0
~~~

## lyreworst

~~~bash
pids=()
for ((i=0;i<10;i++));do ( python3 -Bu shift/src/lyreworst.py "$i" 10 ) & pids+=($!);done
fail=0
for p in "${pids[@]}";do wait "$p" || fail=1; done
test "$fail" = 0

~~~
