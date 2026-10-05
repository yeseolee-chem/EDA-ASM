# HW_REPORT — SPEC_D1_FIX1 §10 하드웨어 진단 (보고만, 설정 변경 없음)

- 잡 24044386.pbs · 노드 node0300 · 2026-10-05T19:38:23+0900
- 같은 PBS 머리줄(worker.pbs): select=1:ncpus=68:mpiprocs=1:ompthreads=68, 큐 normal
- ORCA /home01/e1977a01/orca_6_1_1_linux_x86-64_shared_openmpi418_avx2/orca · MPI /home01/e1977a01/d1_env/openmpi-4.1.8f · OMPI_MCA_btl=self,vader,tcp

## CPU (lscpu)

```
Architecture:          x86_64
CPU op-mode(s):        32-bit, 64-bit
Byte Order:            Little Endian
CPU(s):                68
On-line CPU(s) list:   0-67
Thread(s) per core:    1
Core(s) per socket:    68
Socket(s):             1
NUMA node(s):          1
Vendor ID:             GenuineIntel
CPU family:            6
Model:                 87
Model name:            Intel(R) Xeon Phi(TM) CPU 7250 @ 1.40GHz
Stepping:              1
CPU MHz:               1400.000
CPU max MHz:           1401.0000
CPU min MHz:           1000.0000
BogoMIPS:              2793.50
L1d cache:             32K
L1i cache:             32K
L2 cache:              1024K
NUMA node0 CPU(s):     0-67
Flags:                 fpu vme de pse tsc msr pae mce cx8 apic sep mtrr pge mca cmov pat pse36 clflush dts acpi mmx fxsr sse sse2 ss ht tm pbe syscall nx pdpe1gb rdtscp lm constant_tsc arch_perfmon pebs bts rep_good nopl xtopology nonstop_tsc aperfmperf eagerfpu pni pclmulqdq dtes64 monitor ds_cpl est tm2 ssse3 fma cx16 xtpr pdcm sse4_1 sse4_2 x2apic movbe popcnt tsc_deadline_timer aes xsave avx f16c rdrand lahf_lm abm 3dnowprefetch ring3mwait epb rsb_ctxsw ibrs ibpb fsgsbase tsc_adjust bmi1 avx2 smep bmi2 erms avx512f rdseed adx avx512pf avx512er avx512cd xsaveopt dtherm ida arat pln pts spec_ctrl
```

## 할당

- nproc: 1
- taskset: pid 879's current affinity list: 0-67
- /proc/self/status Cpus_allowed_list: 0-67

qstat -f $PBS_JOBID (scontrol show job 에 해당):
```
Job Id: 24044386.pbs
    Job_Name = d1hw
    Job_Owner = e1977a01@cn1
    job_state = R
    queue = normal
    server = pbs1
    Account_Name = etc
    Checkpoint = u
    ctime = Mon Oct  5 19:37:45 2026
    Error_Path = cn1:/scratch/e1977a01/d1_run/d1hw.e24044386
    exec_host = node0300/0*68
    exec_vnode = (node0300:ncpus=68)
    Hold_Types = n
    Join_Path = oe
    Keep_Files = n
    Mail_Points = a
    mtime = Mon Oct  5 19:38:12 2026
    Output_Path = login05.cm:/scratch/e1977a01/d1_run/nurion/hw_diag.pbslog
    Priority = 15
    qtime = Mon Oct  5 19:37:45 2026
    Rerunable = False
    Resource_List.hold_etime = 0
    Resource_List.knl_cluster_mode = quadrant
    Resource_List.knl_memory_mode = cache
    Resource_List.mpiprocs = 1
    Resource_List.ncpus = 68
    Resource_List.nodect = 1
    Resource_List.org_ncpus = 68
    Resource_List.place = scatter
    Resource_List.qlist = normal
    Resource_List.select = 1:mpiprocs=1:ompthreads=68:ncpus=68
    Resource_List.walltime = 06:00:00
    stime = Mon Oct  5 19:38:20 2026
    substate = 41
    Variable_List = PBS_O_HOME=/home01/e1977a01,PBS_O_LANG=en_US.UTF-8,
	PBS_O_LOGNAME=e1977a01,
	PBS_O_PATH=/cm/local/apps/environment-modules/4.0.0//bin:/usr/local/bi
	n:/usr/bin:/usr/local/sbin:/usr/sbin:/opt/ddn/ime/bin:/sbin:/usr/sbin:/
	cm/local/apps/environment-modules/3.2.10/bin:/opt/pbs/bin:/home01/e1977
	a01/.local/bin:/home01/e1977a01/bin,
	PBS_O_MAIL=/var/spool/mail/e1977a01,PBS_O_SHELL=/bin/bash,
	PBS_O_HOST=login05.cm,PBS_O_WORKDIR=/scratch/e1977a01/d1_run,
	PBS_O_SYSTEM=Linux,MODULE_VERSION_STACK=3.2.10,
	MANPATH=/cm/local/apps/environment-modules/4.0.0//share/man:/usr/local
	/share/man:/usr/share/man/overrides:/usr/share/man:/opt/ddn/ime/share/m
	an:/opt/ddn/ime/share/man:/cm/local/apps/environment-modules/current/sh
	are/man:/opt/pbs/share/man,XDG_SESSION_ID=274763,HOSTNAME=login05,
	_LMFILES__modshare=/opt/cray/craype/default/modulefiles/craype-network
	-opa:1,
	MODULEPATH_modshare=/opt/cray/modulefiles:1:/apps/Modules/modulefiles/
	mpi:1:/apps/Modules/modulefiles/compilers:1:/apps/Modules/modulefiles/a
	pplications:1:/apps/Modules/modulefiles/libraries_using_mpi:1:/apps/Mod
	ules/modulefiles/test:1:/apps/Modules/modulefiles/etc:1:/apps/Modules/m
	odulefiles/commercial:1:/apps/Modules/modulefiles/crayadm:1:/apps/Modul
	es/modulefiles/libraries:1:/opt/cray/craype/default/modulefiles:1,
	SHELL=/bin/bash,TERM=xterm-256color,HISTSIZE=20000,
	SSH_CLIENT=10.141.67.133 57286 22,LD_PRELOAD=,SSH_TTY=/dev/pts/6,
	USER=e1977a01,LD_LIBRARY_PATH=/opt/cray/lib64:,
	LS_COLORS=rs=0:di=38;5;27:ln=38;5;51:mh=44;38;5;15:pi=40;38;5;11:so=38
	;5;13:do=38;5;5:bd=48;5;232;38;5;11:cd=48;5;232;38;5;3:or=48;5;232;38;5
```

pbsnodes node0300 (scontrol show node 에 해당: resources_available.ncpus, jobs, state):
```
node0300
     Mom = node0300
     ntype = PBS
     state = job-busy
     pcpus = 68
     jobs = 24044386.pbs/0, 24044386.pbs/1, 24044386.pbs/2, 24044386.pbs/3, 24044386.pbs/4, 24044386.pbs/5, 24044386.pbs/6, 24044386.pbs/7, 24044386.pbs/8, 24044386.pbs/9, 24044386.pbs/10, 24044386.pbs/11, 24044386.pbs/12, 24044386.pbs/13, 24044386.pbs/14, 24044386.pbs/15, 24044386.pbs/16, 24044386.pbs/17, 24044386.pbs/18, 24044386.pbs/19, 24044386.pbs/20, 24044386.pbs/21, 24044386.pbs/22, 24044386.pbs/23, 24044386.pbs/24, 24044386.pbs/25, 24044386.pbs/26, 24044386.pbs/27, 24044386.pbs/28, 24044386.pbs/29, 24044386.pbs/30, 24044386.pbs/31, 24044386.pbs/32, 24044386.pbs/33, 24044386.pbs/34, 24044386.pbs/35, 24044386.pbs/36, 24044386.pbs/37, 24044386.pbs/38, 24044386.pbs/39, 24044386.pbs/40, 24044386.pbs/41, 24044386.pbs/42, 24044386.pbs/43, 24044386.pbs/44, 24044386.pbs/45, 24044386.pbs/46, 24044386.pbs/47, 24044386.pbs/48, 24044386.pbs/49, 24044386.pbs/50, 24044386.pbs/51, 24044386.pbs/52, 24044386.pbs/53, 24044386.pbs/54, 24044386.pbs/55, 24044386.pbs/56, 24044386.pbs/57, 24044386.pbs/58, 24044386.pbs/59, 24044386.pbs/60, 24044386.pbs/61, 24044386.pbs/62, 24044386.pbs/63, 24044386.pbs/64, 24044386.pbs/65, 24044386.pbs/66, 24044386.pbs/67
     resources_available.arch = linux
     resources_available.host = node0300
     resources_available.hpmem = 0b
     resources_available.knl_cluster_mode = all,quadrant
     resources_available.mem = 95389mb
     resources_available.ncpus = 68
     resources_available.opa_edge_sw = all,core_L101,sw_r10u40,sw_r10u40_02
     resources_available.qlist = knl_all,normal,test
     resources_available.vmem = 95389mb
     resources_available.vnode = node0300
     resources_assigned.accelerator_memory = 0kb
     resources_assigned.hbmem = 0kb
     resources_assigned.mem = 0kb
     resources_assigned.naccelerators = 0
     resources_assigned.ncpus = 68
     resources_assigned.vmem = 0kb
     resv_enable = True
     sharing = default_shared
     license = l
     last_state_change_time = Mon Oct  5 19:38:12 2026
     last_used_time = Mon Oct  5 19:32:07 2026

```

이 노드의 다른 잡 (pbsnodes 의 jobs 줄):
```
     jobs = 24044386.pbs/0, 24044386.pbs/1, 24044386.pbs/2, 24044386.pbs/3, 24044386.pbs/4, 24044386.pbs/5, 24044386.pbs/6, 24044386.pbs/7, 24044386.pbs/8, 24044386.pbs/9, 24044386.pbs/10, 24044386.pbs/11, 24044386.pbs/12, 24044386.pbs/13, 24044386.pbs/14, 24044386.pbs/15, 24044386.pbs/16, 24044386.pbs/17, 24044386.pbs/18, 24044386.pbs/19, 24044386.pbs/20, 24044386.pbs/21, 24044386.pbs/22, 24044386.pbs/23, 24044386.pbs/24, 24044386.pbs/25, 24044386.pbs/26, 24044386.pbs/27, 24044386.pbs/28, 24044386.pbs/29, 24044386.pbs/30, 24044386.pbs/31, 24044386.pbs/32, 24044386.pbs/33, 24044386.pbs/34, 24044386.pbs/35, 24044386.pbs/36, 24044386.pbs/37, 24044386.pbs/38, 24044386.pbs/39, 24044386.pbs/40, 24044386.pbs/41, 24044386.pbs/42, 24044386.pbs/43, 24044386.pbs/44, 24044386.pbs/45, 24044386.pbs/46, 24044386.pbs/47, 24044386.pbs/48, 24044386.pbs/49, 24044386.pbs/50, 24044386.pbs/51, 24044386.pbs/52, 24044386.pbs/53, 24044386.pbs/54, 24044386.pbs/55, 24044386.pbs/56, 24044386.pbs/57, 24044386.pbs/58, 24044386.pbs/59, 24044386.pbs/60, 24044386.pbs/61, 24044386.pbs/62, 24044386.pbs/63, 24044386.pbs/64, 24044386.pbs/65, 24044386.pbs/66, 24044386.pbs/67
```

## 저장

```
Filesystem                                     Type    Size  Used Avail Use% Mounted on
10.149.200.33@o2ib:10.149.200.34@o2ib:/scratch lustre   19P   11P  6.5P  63% /scratch
tmpfs                                          tmpfs    85G  5.0G   80G   6% /
```

## 기준 계산: C0020 TS 구조, B3LYP-D3BJ/def2-SVP 단일점 (1프로세스 · 8프로세스)

- 구조: /scratch/e1977a01/d1_scratch/jobs_pilot_v1/C0020/ts.xyz (25 원자, 전하 0, 다중도 1)
- 1프로세스: 벽시계 1062 s · TOTAL RUN TIME: 0 days 0 hours 17 minutes 41 seconds 758 msec

8프로세스 계산 도중 (45 s 뒤) 배치 — ps -eo pid,psr,pcpu,comm | grep orca:
```
12414  29  0.5 orca
12851  46  101 orca_leanscf_mp
12852   2  101 orca_leanscf_mp
12853   4  101 orca_leanscf_mp
12854  42  101 orca_leanscf_mp
12855  12  101 orca_leanscf_mp
12856  67  101 orca_leanscf_mp
12857  66  101 orca_leanscf_mp
12858  36  101 orca_leanscf_mp
```
- /proc/loadavg: 4.86 2.43 12.27 9/900 13022
- 서로 다른 코어(psr) 수: 8

- 8프로세스: 벽시계 167 s (도중 관찰 포함) · TOTAL RUN TIME: 0 days 0 hours 2 minutes 47 seconds 514 msec
- 8프로세스 확인:            *        Program running with 8 parallel MPI-processes     *

단계별 시간표 (sp_1.out, TIMINGS):
```
Timings for individual modules:

Sum of individual times          ...     1060.961 sec (=  17.683 min)
Startup calculation              ...       22.902 sec (=   0.382 min)   2.2 %
SCF iterations                   ...     1037.499 sec (=  17.292 min)  97.8 %
Property calculations            ...        0.560 sec (=   0.009 min)   0.1 %
                             ****ORCA TERMINATED NORMALLY****
TOTAL RUN TIME: 0 days 0 hours 17 minutes 41 seconds 758 msec
```
- sp_1: FINAL SINGLE POINT ENERGY      -622.399810014580

단계별 시간표 (sp_8.out, TIMINGS):
```
Timings for individual modules:

Sum of individual times          ...      165.552 sec (=   2.759 min)
Startup calculation              ...       10.965 sec (=   0.183 min)   6.6 %
SCF iterations                   ...      152.620 sec (=   2.544 min)  92.2 %
Property calculations            ...        1.967 sec (=   0.033 min)   1.2 %
                             ****ORCA TERMINATED NORMALLY****
TOTAL RUN TIME: 0 days 0 hours 2 minutes 47 seconds 514 msec
```
- sp_8: FINAL SINGLE POINT ENERGY      -622.399810014580

## 판단에 쓸 것 (설정은 바꾸지 않는다 — 바꿀 것이 보이면 제안만)

- 코어당 스레드 1: 할당 68 은 물리 코어
- 8프로세스 / 1프로세스 시간 비: 위 TOTAL RUN TIME 두 줄로 (8배에 가까울수록 병렬 효율이 좋다)
- 출력 사본: /scratch/e1977a01/d1_scratch/hw_diag/24044386/
