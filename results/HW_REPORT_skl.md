# HW_REPORT — SPEC_D1_FIX1 §10 하드웨어 진단 (보고만, 설정 변경 없음)

- 잡 24044434.pbs · 노드 cpu0062 · 2026-10-05T19:59:54+0900
- 같은 PBS 머리줄(worker.pbs): select=1:ncpus=68:mpiprocs=1:ompthreads=68, 큐 normal
- ORCA /home01/e1977a01/orca_6_1_1_linux_x86-64_shared_openmpi418_avx2/orca · MPI /home01/e1977a01/d1_env/openmpi-4.1.8f · OMPI_MCA_btl=self,vader,tcp

## CPU (lscpu)

```
Architecture:          x86_64
CPU op-mode(s):        32-bit, 64-bit
Byte Order:            Little Endian
CPU(s):                40
On-line CPU(s) list:   0-39
Thread(s) per core:    1
Core(s) per socket:    20
Socket(s):             2
NUMA node(s):          2
Vendor ID:             GenuineIntel
CPU family:            6
Model:                 85
Model name:            Intel(R) Xeon(R) Gold 6148 CPU @ 2.40GHz
Stepping:              4
CPU MHz:               3100.048
CPU max MHz:           3700.0000
CPU min MHz:           1000.0000
BogoMIPS:              4800.00
Virtualization:        VT-x
L1d cache:             32K
L1i cache:             32K
L2 cache:              1024K
L3 cache:              28160K
NUMA node0 CPU(s):     0-19
NUMA node1 CPU(s):     20-39
Flags:                 fpu vme de pse tsc msr pae mce cx8 apic sep mtrr pge mca cmov pat pse36 clflush dts acpi mmx fxsr sse sse2 ss ht tm pbe syscall nx pdpe1gb rdtscp lm constant_tsc art arch_perfmon pebs bts rep_good nopl xtopology nonstop_tsc aperfmperf eagerfpu pni pclmulqdq dtes64 monitor ds_cpl vmx smx est tm2 ssse3 sdbg fma cx16 xtpr pdcm pcid dca sse4_1 sse4_2 x2apic movbe popcnt tsc_deadline_timer aes xsave avx f16c rdrand lahf_lm abm 3dnowprefetch epb cat_l3 cdp_l3 invpcid_single ssbd mba rsb_ctxsw ibrs ibpb stibp tpr_shadow vnmi flexpriority ept vpid fsgsbase tsc_adjust bmi1 hle avx2 smep bmi2 erms invpcid rtm cqm mpx rdt_a avx512f avx512dq rdseed adx smap clflushopt clwb intel_pt avx512cd avx512bw avx512vl xsaveopt xsavec xgetbv1 cqm_llc cqm_occup_llc cqm_mbm_total cqm_mbm_local dtherm ida arat pln pts hwp hwp_act_window hwp_epp hwp_pkg_req pku ospke md_clear spec_ctrl intel_stibp flush_l1d
```

## 할당

- nproc: 1
- taskset: pid 79499's current affinity list: 0-39
- /proc/self/status Cpus_allowed_list: 0-39

qstat -f $PBS_JOBID (scontrol show job 에 해당):
```
Job Id: 24044434.pbs
    Job_Name = d1hwS
    Job_Owner = e1977a01@cn1
    job_state = R
    queue = norm_skl
    server = pbs1
    Account_Name = etc
    Checkpoint = u
    ctime = Mon Oct  5 19:59:11 2026
    Error_Path = cn1:/scratch/e1977a01/d1_run/d1hwS.e24044434
    exec_host = cpu0062/0*40
    exec_vnode = (cpu0062:ncpus=40)
    Hold_Types = n
    Join_Path = oe
    Keep_Files = n
    Mail_Points = a
    mtime = Mon Oct  5 19:59:50 2026
    Output_Path = login05.cm:/scratch/e1977a01/d1_run/nurion/hw_diag.pbslog
    Priority = 15
    qtime = Mon Oct  5 19:59:11 2026
    Rerunable = False
    Resource_List.hold_etime = 0
    Resource_List.mpiprocs = 1
    Resource_List.ncpus = 40
    Resource_List.nodect = 1
    Resource_List.org_ncpus = 40
    Resource_List.place = scatter
    Resource_List.qlist = norm_skl
    Resource_List.select = 1:mpiprocs=1:ompthreads=40:ncpus=40
    Resource_List.walltime = 06:00:00
    stime = Mon Oct  5 19:59:53 2026
    substate = 41
    Variable_List = PBS_O_HOME=/home01/e1977a01,PBS_O_LANG=en_US.UTF-8,
	PBS_O_LOGNAME=e1977a01,
	PBS_O_PATH=/cm/local/apps/environment-modules/4.0.0//bin:/usr/local/bi
	n:/usr/bin:/usr/local/sbin:/usr/sbin:/opt/ddn/ime/bin:/sbin:/usr/sbin:/
	cm/local/apps/environment-modules/3.2.10/bin:/opt/pbs/bin:/home01/e1977
	a01/.local/bin:/home01/e1977a01/bin,
	PBS_O_MAIL=/var/spool/mail/e1977a01,PBS_O_SHELL=/bin/bash,
	PBS_O_HOST=login05.cm,PBS_O_WORKDIR=/scratch/e1977a01/d1_run,
	PBS_O_SYSTEM=Linux,HW_TAG=skl,MODULE_VERSION_STACK=3.2.10,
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
	;9:mi=05;48;5;232;38;5;15:su=48;5;196;38;5;15:sg=48;5;11;38;5;16:ca=48;
	5;196;38;5;226:tw=48;5;10;38;5;16:ow=48;5;10;38;5;21:st=48;5;21;38;5;15
```

pbsnodes cpu0062 (scontrol show node 에 해당: resources_available.ncpus, jobs, state):
```
cpu0062
     Mom = cpu0062
     ntype = PBS
     state = job-busy
     pcpus = 40
     jobs = 24044434.pbs/0, 24044434.pbs/1, 24044434.pbs/2, 24044434.pbs/3, 24044434.pbs/4, 24044434.pbs/5, 24044434.pbs/6, 24044434.pbs/7, 24044434.pbs/8, 24044434.pbs/9, 24044434.pbs/10, 24044434.pbs/11, 24044434.pbs/12, 24044434.pbs/13, 24044434.pbs/14, 24044434.pbs/15, 24044434.pbs/16, 24044434.pbs/17, 24044434.pbs/18, 24044434.pbs/19, 24044434.pbs/20, 24044434.pbs/21, 24044434.pbs/22, 24044434.pbs/23, 24044434.pbs/24, 24044434.pbs/25, 24044434.pbs/26, 24044434.pbs/27, 24044434.pbs/28, 24044434.pbs/29, 24044434.pbs/30, 24044434.pbs/31, 24044434.pbs/32, 24044434.pbs/33, 24044434.pbs/34, 24044434.pbs/35, 24044434.pbs/36, 24044434.pbs/37, 24044434.pbs/38, 24044434.pbs/39
     resources_available.arch = linux
     resources_available.host = cpu0062
     resources_available.hpmem = 0b
     resources_available.mem = 191409mb
     resources_available.ncpus = 40
     resources_available.opa_edge_sw = all,core_L101,sw_r04u40,sw_r04u40_01
     resources_available.qlist = skl_all,norm_skl,commercial
     resources_available.vmem = 191409mb
     resources_available.vnode = cpu0062
     resources_assigned.accelerator_memory = 0kb
     resources_assigned.hbmem = 0kb
     resources_assigned.mem = 0kb
     resources_assigned.naccelerators = 0
     resources_assigned.ncpus = 40
     resources_assigned.vmem = 0kb
     comment = Hook pbs_cgroups: Unable to clean up one or more cgroups
     resv_enable = True
     sharing = default_shared
     license = l
     last_state_change_time = Mon Oct  5 19:59:50 2026
     last_used_time = Mon Oct  5 19:57:19 2026

```

이 노드의 다른 잡 (pbsnodes 의 jobs 줄):
```
     jobs = 24044434.pbs/0, 24044434.pbs/1, 24044434.pbs/2, 24044434.pbs/3, 24044434.pbs/4, 24044434.pbs/5, 24044434.pbs/6, 24044434.pbs/7, 24044434.pbs/8, 24044434.pbs/9, 24044434.pbs/10, 24044434.pbs/11, 24044434.pbs/12, 24044434.pbs/13, 24044434.pbs/14, 24044434.pbs/15, 24044434.pbs/16, 24044434.pbs/17, 24044434.pbs/18, 24044434.pbs/19, 24044434.pbs/20, 24044434.pbs/21, 24044434.pbs/22, 24044434.pbs/23, 24044434.pbs/24, 24044434.pbs/25, 24044434.pbs/26, 24044434.pbs/27, 24044434.pbs/28, 24044434.pbs/29, 24044434.pbs/30, 24044434.pbs/31, 24044434.pbs/32, 24044434.pbs/33, 24044434.pbs/34, 24044434.pbs/35, 24044434.pbs/36, 24044434.pbs/37, 24044434.pbs/38, 24044434.pbs/39
```

## 저장

```
Filesystem                                     Type    Size  Used Avail Use% Mounted on
10.149.200.33@o2ib:10.149.200.34@o2ib:/scratch lustre   19P   11P  6.5P  63% /scratch
/dev/sda2                                      xfs     931G   42G  889G   5% /
```

## 기준 계산: C0020 TS 구조, B3LYP-D3BJ/def2-SVP 단일점 (1프로세스 · 8프로세스)

- 구조: /scratch/e1977a01/d1_scratch/jobs_pilot_v1/C0020/ts.xyz (25 원자, 전하 0, 다중도 1)
- 1프로세스: 벽시계 167 s · TOTAL RUN TIME: 0 days 0 hours 2 minutes 47 seconds 140 msec

8프로세스 계산 도중 (45 s 뒤) 배치 — ps -eo pid,psr,pcpu,comm | grep orca:
```
```
- /proc/loadavg: 2.60 11.78 19.85 1/1674 82004
- 서로 다른 코어(psr) 수: 0

- 8프로세스: 벽시계 45 s (도중 관찰 포함) · TOTAL RUN TIME: 0 days 0 hours 0 minutes 28 seconds 637 msec
- 8프로세스 확인:            *        Program running with 8 parallel MPI-processes     *

단계별 시간표 (sp_1.out, TIMINGS):
```
Timings for individual modules:

Sum of individual times          ...      166.887 sec (=   2.781 min)
Startup calculation              ...        3.412 sec (=   0.057 min)   2.0 %
SCF iterations                   ...      163.356 sec (=   2.723 min)  97.9 %
Property calculations            ...        0.118 sec (=   0.002 min)   0.1 %
                             ****ORCA TERMINATED NORMALLY****
TOTAL RUN TIME: 0 days 0 hours 2 minutes 47 seconds 140 msec
```
- sp_1: FINAL SINGLE POINT ENERGY      -622.399810014580

단계별 시간표 (sp_8.out, TIMINGS):
```
Timings for individual modules:

Sum of individual times          ...       28.011 sec (=   0.467 min)
Startup calculation              ...        2.280 sec (=   0.038 min)   8.1 %
SCF iterations                   ...       25.082 sec (=   0.418 min)  89.5 %
Property calculations            ...        0.648 sec (=   0.011 min)   2.3 %
                             ****ORCA TERMINATED NORMALLY****
TOTAL RUN TIME: 0 days 0 hours 0 minutes 28 seconds 637 msec
```
- sp_8: FINAL SINGLE POINT ENERGY      -622.399810014581

## 판단에 쓸 것 (설정은 바꾸지 않는다 — 바꿀 것이 보이면 제안만)

- 코어당 스레드 1: 할당 68 은 물리 코어
- 8프로세스 / 1프로세스 시간 비: 위 TOTAL RUN TIME 두 줄로 (8배에 가까울수록 병렬 효율이 좋다)
- 출력 사본: /scratch/e1977a01/d1_scratch/hw_diag/24044434_skl/
