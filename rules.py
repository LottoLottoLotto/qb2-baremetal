# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

def rules(ctx):
    compile_opts = [
        '-O3', '-std=gnu++20', '-I_out',
        '-Wall', '-Wextra', '-Wpedantic', '-Wconversion', '-Wshadow', '-Werror', '-Wno-unused-parameter',
    ]
    if ctx.host.arch == 'x86_64':
        compile_opts += ['-march=x86-64-v3']

    sfpi_path = ctx.env.get('SFPI_PATH', '/opt/tenstorrent/sfpi')
    sfpi_gxx = f'{sfpi_path}/compiler/bin/riscv-tt-elf-g++'
    sfpi_objcopy = f'{sfpi_path}/compiler/bin/riscv-tt-elf-objcopy'
    sfpi_objdump = f'{sfpi_path}/compiler/bin/riscv-tt-elf-objdump'

    fw_incs = [
        '_out/brisc.inc',
        '_out/erisc_qb2.inc',
        '_out/brisc_mm.inc',
        '_out/trisc0_mm.inc',
        '_out/trisc1_mm.inc',
        '_out/trisc2_mm.inc',
        '_out/brisc_dram_bench.inc',
        '_out/worker_db_ncrisc.inc',
        '_out/worker_db_trisc0.inc',
        '_out/worker_db_trisc1.inc',
        '_out/worker_db_trisc2.inc',
        '_out/nc_tramp.inc',
        '_out/brisc_nc_dec.inc',
        '_out/worker_nc_dec_ncrisc.inc',
        '_out/worker_nc_dec_trisc0.inc',
        '_out/worker_nc_dec_trisc1.inc',
        '_out/worker_nc_dec_trisc2.inc',
        # --- S5A_V2_DECODE ---
        '_out/brisc_nc_dec_b1.inc',
        '_out/worker_nc_dec_b1_ncrisc.inc',
        '_out/worker_nc_dec_b1_trisc0.inc',
        '_out/worker_nc_dec_b1_trisc1.inc',
        '_out/worker_nc_dec_b1_trisc2.inc',
        # --- /S5A_V2_DECODE ---
        '_out/brisc_nc_pf.inc',
        '_out/ncrisc_nc_pf.inc',
        '_out/trisc_nc_pf_0.inc',
        '_out/trisc_nc_pf_1.inc',
        '_out/trisc_nc_pf_2.inc',
        # --- S6_VISION ---
        '_out/brisc_nc_vis.inc',
        '_out/ncrisc_nc_vis.inc',
        '_out/trisc_nc_vis_0.inc',
        '_out/trisc_nc_vis_1.inc',
        '_out/trisc_nc_vis_2.inc',
        # --- /S6_VISION ---
    ]

    cpp_files = ['main.cpp', 'gguf.cpp', 'tokenizer.cpp', 'tensor.cpp', 'requant.cpp', 'tt_backend.cpp', 'unicode.cpp',
                 'nc_convert.cpp', 'nc_runtime.cpp', 'nc_spec_cli.cpp',
                 # --- S6_VISION ---
                 'nc_vis_cli.cpp',
                 # --- /S6_VISION ---
                 # --- S8A_SERVE ---
                 'nc_tekken.cpp',
                 'nc_serve.cpp',
                 # --- /S8A_SERVE ---
                 ]
    library_files = ['chat.cpp', 'json.cpp', 'sampling.cpp', 'serve.cpp', 'session.cpp']
    for file in library_files:
        o_file = f'_out/{file.replace(".cpp", ".o")}'
        ctx.rule(o_file, f'src/{file}', cmd=['g++', *compile_opts, '-MMD', '-c', f'src/{file}', '-o', o_file],
                 depfile=o_file.replace('.o', '.d'))
    o_files = []
    ctx.rule('_out/yyjson.o', 'third_party/yyjson/yyjson.c',
             cmd=['gcc', '-O3', '-march=x86-64-v3', '-MMD', '-c', 'third_party/yyjson/yyjson.c', '-o', '_out/yyjson.o'],
             depfile='_out/yyjson.d')
    o_files.append('_out/yyjson.o')
    ctx.rule('_out/utf8proc.o', 'third_party/utf8proc/utf8proc.c',
             cmd=['gcc', '-O3', '-march=x86-64-v3', '-DUTF8PROC_STATIC', '-MMD', '-c',
                  'third_party/utf8proc/utf8proc.c', '-o', '_out/utf8proc.o'],
             depfile='_out/utf8proc.d')
    o_files.append('_out/utf8proc.o')
    for lf in ('llhttp', 'api', 'http'):
        lo = f'_out/llhttp_{lf}.o'
        ctx.rule(lo, f'third_party/llhttp/src/{lf}.c',
                 cmd=['gcc', '-O3', '-march=x86-64-v3', '-Ithird_party/llhttp/include', '-MMD', '-c',
                      f'third_party/llhttp/src/{lf}.c', '-o', lo],
                 depfile=lo.replace('.o', '.d'))
        o_files.append(lo)
    for file in cpp_files:
        src_file = f'src/{file}'
        o_file = f'_out/{file.replace(".cpp", ".o")}'
        d_file = o_file.replace('.o', '.d')
        inputs = [src_file]
        if file in ('tt_backend.cpp', 'nc_runtime.cpp'):
            inputs += fw_incs
        cmd = ['g++', *compile_opts, '-MMD', '-c', src_file, '-o', o_file]
        ctx.rule(o_file, inputs, cmd=cmd, depfile=d_file)
        o_files += [o_file]

    matvec_objects = []
    for isa in ('v3', 'v4'):
        obj = f'_out/tt_matvec_{isa}.o'
        ctx.rule(obj, 'src/tt_matvec.cpp',
                 cmd=['g++', *compile_opts, f'-march=x86-64-{isa}', '-Wno-psabi', '-MMD',
                      '-c', 'src/tt_matvec.cpp', '-o', obj], depfile=obj.replace('.o', '.d'))
        matvec_objects.append(obj)
    o_files += matvec_objects
    o_files.append('_out/json.o')

    target = '_out/tt-lab'
    ctx.rule(target, o_files, cmd=['g++', *compile_opts, *o_files, '-o', target, '-ldl', '-lpthread'])

    test_o_files = ['_out/tests.o', '_out/tensor.o', '_out/gguf.o', '_out/requant.o', '_out/sampling.o',
                    '_out/session.o', '_out/unicode.o', '_out/json.o', '_out/nc_tekken.o', '_out/utf8proc.o',
                    '_out/yyjson.o', '_out/llhttp_llhttp.o', '_out/llhttp_api.o', '_out/llhttp_http.o']
    ctx.rule('_out/tests.o', 'src/tests.cpp',
             cmd=['g++', *compile_opts, '-MMD', '-c', 'src/tests.cpp', '-o', '_out/tests.o'],
             depfile='_out/tests.d')

    target = '_out/test-core'
    ctx.rule(target, test_o_files, cmd=['g++', *compile_opts, *test_o_files, '-o', target, '-lpthread'])

    ctx.rule('_out/serve_test.o', 'tests/serve.cpp',
             cmd=['g++', *compile_opts, '-Isrc', '-MMD', '-c', 'tests/serve.cpp', '-o', '_out/serve_test.o'],
             depfile='_out/serve_test.d')
    serve_objects = ['_out/serve_test.o', '_out/serve.o', '_out/chat.o', '_out/json.o', '_out/sampling.o',
                     '_out/tokenizer.o', '_out/unicode.o', '_out/gguf.o', '_out/tensor.o']
    ctx.rule('_out/test-serve', serve_objects, cmd=['g++', *compile_opts, *serve_objects, '-o', '_out/test-serve'])

    ctx.rule('_out/host_dispatch.o', 'tests/host_dispatch.cpp',
             cmd=['g++', *compile_opts, '-Isrc', '-MMD', '-c', 'tests/host_dispatch.cpp',
                  '-o', '_out/host_dispatch.o'], depfile='_out/host_dispatch.d')
    dispatch_objects = ['_out/host_dispatch.o', '_out/tensor.o', *matvec_objects]
    ctx.rule('_out/test-host-dispatch', dispatch_objects,
             cmd=['g++', *compile_opts, *dispatch_objects, '-o', '_out/test-host-dispatch'])

    sfpi_opts = [
        '-O2', '-std=gnu++20', '-Wall', '-Wextra', '-Werror', '-Wno-unused-parameter',
        '-fno-exceptions', '-fno-rtti', '-fno-threadsafe-statics',
        '-ffreestanding', '-fno-builtin', '-ffp-contract=fast',
        '-mcpu=tt-bh', '-march=rv32imf_zba_zbb_zicsr_zifencei', '-mabi=ilp32f',
    ]
    ctx.rule('_out/kernels_sfpu.inc', ['src/kernels.sfpu', 'tools/sfpu.py'],
             cmd=['python3', 'tools/sfpu.py', 'src/kernels.sfpu', '-o', '_out/kernels_sfpu.inc'])
    ctx.rule('_out/kernels_sfpu.effects', ['src/kernels.sfpu', 'tools/sfpu.py'],
             cmd=['python3', 'tools/sfpu.py', 'src/kernels.sfpu', '--effects', '-o', '_out/kernels_sfpu.effects'])

    def add_fw_bin_inc(name, extra_deps, compile_cmd, check_no_fdiv=True):
        elf = f'_out/{name}.elf'
        binf = f'_out/{name}.bin'
        inc = f'_out/{name}.inc'
        dep = f'_out/{name}.d'
        ctx.rule(elf, extra_deps, cmd=compile_cmd, depfile=dep)
        if check_no_fdiv:
            ctx.rule(binf, elf, cmd=['/bin/sh', '-c',
                                     f'! {sfpi_objdump} -d {elf} | grep -qE "fdiv|fsqrt|fcvt\\.w\\.s.*rtz" '
                                     f'&& {sfpi_objcopy} -O binary {elf} {binf}'])
        else:
            ctx.rule(binf, elf, cmd=[sfpi_objcopy, '-O', 'binary', elf, binf])
        ctx.rule(inc, binf, cmd=['/bin/sh', '-c',
                                 f"od -An -v -t x1 {binf} | sed 's/[0-9a-f][0-9a-f]/0x&,/g' > {inc}"])

    add_fw_bin_inc(
        'brisc',
        ['src/brisc_entry.S', 'src/brisc.cpp', 'src/brisc.ld', '_out/kernels_sfpu.inc'],
        [sfpi_gxx, *sfpi_opts, '-I_out', '-MMD', '-MF', '_out/brisc.d', '-nostdlib',
         '-Wl,-T,src/brisc.ld', '-Wl,--no-warn-rwx-segments',
         '-o', '_out/brisc.elf', 'src/brisc_entry.S', 'src/brisc.cpp'],
    )
    add_fw_bin_inc(
        'erisc_qb2',
        ['src/erisc_entry.S', 'src/erisc_qb2.cpp', 'src/erisc.ld'],
        [sfpi_gxx, *sfpi_opts, '-Isrc', '-MMD', '-MF', '_out/erisc_qb2.d', '-nostdlib',
         '-Wl,-T,src/erisc.ld', '-Wl,--no-warn-rwx-segments',
         '-o', '_out/erisc_qb2.elf', 'src/erisc_entry.S', 'src/erisc_qb2.cpp'],
    )
    add_fw_bin_inc(
        'brisc_mm',
        ['src/brisc_entry.S', 'src/brisc_mm.cpp', 'src/brisc.ld'],
        [sfpi_gxx, *sfpi_opts, '-Isrc', '-MMD', '-MF', '_out/brisc_mm.d', '-nostdlib',
         '-Wl,-T,src/brisc.ld', '-Wl,--no-warn-rwx-segments',
         '-o', '_out/brisc_mm.elf', 'src/brisc_entry.S', 'src/brisc_mm.cpp'],
    )
    for t_idx, base_addr in ((0, '0x08000'), (1, '0x0C000'), (2, '0x10000')):
        add_fw_bin_inc(
            f'trisc{t_idx}_mm',
            ['src/trisc_entry.S', 'src/trisc_mm.cpp', 'src/trisc.ld'],
            [sfpi_gxx, *sfpi_opts, '-Isrc', f'-DTT_TRISC_INDEX={t_idx}', '-MMD', '-MF', f'_out/trisc{t_idx}_mm.d',
             '-nostdlib', '-Wl,-T,src/trisc.ld', f'-Wl,--defsym=trisc_base={base_addr}',
             '-Wl,--defsym=trisc_bytes=0x4000', '-Wl,--no-warn-rwx-segments', '-o', f'_out/trisc{t_idx}_mm.elf',
             'src/trisc_entry.S', 'src/trisc_mm.cpp'],
        )
    add_fw_bin_inc(
        'brisc_dram_bench',
        ['src/brisc_entry.S', 'src/brisc_dram_bench.cpp', 'src/brisc.ld'],
        [sfpi_gxx, *sfpi_opts, '-Isrc', '-MMD', '-MF', '_out/brisc_dram_bench.d', '-nostdlib',
         '-Wl,-T,src/brisc.ld', '-Wl,--no-warn-rwx-segments',
         '-o', '_out/brisc_dram_bench.elf', 'src/brisc_entry.S', 'src/brisc_dram_bench.cpp'],
    )
    for name, risc_id, base_addr, limit_addr, stack_top in (
        ('worker_db_ncrisc', 1, '0x15F000', '0x167000', '0xFFB02000'),
        ('worker_db_trisc0', 2, '0x167000', '0x16F000', '0xFFB01000'),
        ('worker_db_trisc1', 3, '0x16F000', '0x177000', '0xFFB01000'),
        ('worker_db_trisc2', 4, '0x177000', '0x17D000', '0xFFB01000'),
    ):
        add_fw_bin_inc(
            name,
            ['src/worker_5r_entry.S', 'src/worker_dram_bench.cpp', 'src/worker_5r.ld'],
            [sfpi_gxx, *sfpi_opts, '-Isrc', f'-DWORKER_5R_RISC={risc_id}', f'-DWORKER_5R_STACK_TOP={stack_top}',
             '-MMD', '-MF', f'_out/{name}.d',
             '-nostdlib', '-Wl,-T,src/worker_5r.ld', f'-Wl,--defsym=WORKER_5R_BASE={base_addr}',
             f'-Wl,--defsym=WORKER_5R_LIMIT={limit_addr}',
             '-Wl,--no-warn-rwx-segments', '-o', f'_out/{name}.elf',
             'src/worker_5r_entry.S', 'src/worker_dram_bench.cpp'],
        )
    add_fw_bin_inc(
        'nc_tramp',
        ['src/nc_tramp_entry.S', 'src/nc_tramp.cpp', 'src/nc_tramp.ld'],
        [sfpi_gxx, '-Os', '-std=gnu++20', '-Wall', '-Wextra', '-Werror', '-Wno-unused-parameter',
         '-fno-exceptions', '-fno-rtti', '-fno-threadsafe-statics', '-ffreestanding', '-fno-builtin',
         '-mcpu=tt-bh', '-march=rv32imf_zba_zbb_zicsr_zifencei', '-mabi=ilp32f',
         '-Isrc', '-MMD', '-MF', '_out/nc_tramp.d', '-nostdlib',
         '-Wl,-T,src/nc_tramp.ld', '-Wl,--no-warn-rwx-segments',
         '-o', '_out/nc_tramp.elf', 'src/nc_tramp_entry.S', 'src/nc_tramp.cpp'],
    )
    # --- S5A_V2_DECODE ---
    for mode_suffix, mode_def in (('', '-DNC_DEC_MODE_B8'), ('_b1', '-DNC_DEC_MODE_B1')):
        brisc_name = f'brisc_nc_dec{mode_suffix}'
        add_fw_bin_inc(
            brisc_name,
            ['src/brisc_entry.S', 'src/brisc_nc_dec.cpp', 'src/brisc_nc_dec.ld'],
            [sfpi_gxx, *sfpi_opts, '-Isrc', mode_def, '-MMD', '-MF', f'_out/{brisc_name}.d', '-nostdlib',
             '-Wl,-T,src/brisc_nc_dec.ld', '-Wl,--no-warn-rwx-segments',
             '-o', f'_out/{brisc_name}.elf', 'src/brisc_entry.S', 'src/brisc_nc_dec.cpp'],
        )
        for role, risc_id, base_addr, limit_addr, stack_top in (
            ('ncrisc', 1, '0x157000', '0x15C000', '0xFFB02000'),
            ('trisc0', 2, '0x15C000', '0x163000', '0xFFB01000'),
            ('trisc1', 3, '0x163000', '0x170000', '0xFFB01000'),
            ('trisc2', 4, '0x170000', '0x177000', '0xFFB01000'),
        ):
            w_name = f'worker_nc_dec{mode_suffix}_{role}'
            add_fw_bin_inc(
                w_name,
                ['src/worker_5r_entry.S', 'src/worker_nc_dec.cpp', 'src/worker_5r_dec.ld'],
                [sfpi_gxx, *sfpi_opts, '-Isrc', mode_def, f'-DNC_WORKER_RISC={risc_id}',
                 f'-DWORKER_5R_STACK_TOP={stack_top}', '-MMD', '-MF', f'_out/{w_name}.d',
                 '-nostdlib', '-Wl,-T,src/worker_5r_dec.ld', f'-Wl,--defsym=WORKER_5R_BASE={base_addr}',
                 f'-Wl,--defsym=WORKER_5R_LIMIT={limit_addr}',
                 '-Wl,--no-warn-rwx-segments', '-o', f'_out/{w_name}.elf',
                 'src/worker_5r_entry.S', 'src/worker_nc_dec.cpp'],
            )
    # --- /S5A_V2_DECODE ---
    add_fw_bin_inc(
        'brisc_nc_pf',
        ['src/brisc_entry.S', 'src/brisc_nc_pf.cpp', 'src/brisc_nc.ld'],
        [sfpi_gxx, *sfpi_opts, '-Isrc', '-DTT_MM_PREFILL_LAYOUT', '-MMD', '-MF', '_out/brisc_nc_pf.d', '-nostdlib',
         '-Wl,-T,src/brisc_nc.ld', '-Wl,--no-warn-rwx-segments',
         '-o', '_out/brisc_nc_pf.elf', 'src/brisc_entry.S', 'src/brisc_nc_pf.cpp'],
    )
    # --- S5B_V2_PREFILL ---
    add_fw_bin_inc(
        'ncrisc_nc_pf',
        ['src/worker_5r_entry.S', 'src/ncrisc_nc_pf.cpp', 'src/worker_5r.ld'],
        [sfpi_gxx, *sfpi_opts, '-Os', '-Isrc', '-DTT_MM_PREFILL_LAYOUT', '-DWORKER_5R_STACK_TOP=0xFFB02000',
         '-MMD', '-MF', '_out/ncrisc_nc_pf.d', '-nostdlib', '-Wl,-T,src/worker_5r.ld',
         '-Wl,--defsym=WORKER_5R_BASE=0x157000', '-Wl,--defsym=WORKER_5R_LIMIT=0x15A000',
         '-Wl,--no-warn-rwx-segments', '-o', '_out/ncrisc_nc_pf.elf',
         'src/worker_5r_entry.S', 'src/ncrisc_nc_pf.cpp'],
    )
    for t_idx, base_addr, win_bytes in (
        (0, '0x15A000', '0x8000'),
        (1, '0x162000', '0x10000'),
        (2, '0x172000', '0x5000'),
    ):
        extra_opt = ['-Os'] if t_idx == 1 else []
        add_fw_bin_inc(
            f'trisc_nc_pf_{t_idx}',
            ['src/trisc_entry.S', 'src/trisc_nc_pf.cpp', 'src/trisc.ld'],
            [sfpi_gxx, *sfpi_opts, *extra_opt, '-Isrc', '-DTT_MM_PREFILL_LAYOUT', f'-DTT_TRISC_INDEX={t_idx}',
             '-MMD', '-MF', f'_out/trisc_nc_pf_{t_idx}.d',
             '-nostdlib', '-Wl,-T,src/trisc.ld', f'-Wl,--defsym=trisc_base={base_addr}',
             f'-Wl,--defsym=trisc_bytes={win_bytes}', '-Wl,--no-warn-rwx-segments', '-o', f'_out/trisc_nc_pf_{t_idx}.elf',
             'src/trisc_entry.S', 'src/trisc_nc_pf.cpp'],
        )
    # --- END S5B_V2_PREFILL ---
    # --- S6_VISION ---
    add_fw_bin_inc(
        'brisc_nc_vis',
        ['src/brisc_entry.S', 'src/brisc_nc_vis.cpp', 'src/brisc_nc.ld'],
        [sfpi_gxx, *sfpi_opts, '-Isrc', '-DTT_MM_PREFILL_LAYOUT', '-MMD', '-MF', '_out/brisc_nc_vis.d', '-nostdlib',
         '-Wl,-T,src/brisc_nc.ld', '-Wl,--no-warn-rwx-segments',
         '-o', '_out/brisc_nc_vis.elf', 'src/brisc_entry.S', 'src/brisc_nc_vis.cpp'],
    )
    add_fw_bin_inc(
        'ncrisc_nc_vis',
        ['src/worker_5r_entry.S', 'src/ncrisc_nc_vis.cpp', 'src/worker_5r.ld'],
        [sfpi_gxx, *sfpi_opts, '-Os', '-Isrc', '-DTT_MM_PREFILL_LAYOUT', '-DWORKER_5R_STACK_TOP=0xFFB02000',
         '-MMD', '-MF', '_out/ncrisc_nc_vis.d', '-nostdlib', '-Wl,-T,src/worker_5r.ld',
         '-Wl,--defsym=WORKER_5R_BASE=0x157000', '-Wl,--defsym=WORKER_5R_LIMIT=0x15F000',
         '-Wl,--no-warn-rwx-segments', '-o', '_out/ncrisc_nc_vis.elf',
         'src/worker_5r_entry.S', 'src/ncrisc_nc_vis.cpp'],
    )
    for t_idx, base_addr in ((0, '0x15F000'), (1, '0x167000'), (2, '0x16F000')):
        extra_opt = ['-Os'] if t_idx == 1 else []
        add_fw_bin_inc(
            f'trisc_nc_vis_{t_idx}',
            ['src/trisc_entry.S', 'src/trisc_nc_vis.cpp', 'src/trisc.ld'],
            [sfpi_gxx, *sfpi_opts, *extra_opt, '-Isrc', '-DTT_MM_PREFILL_LAYOUT', f'-DTT_TRISC_INDEX={t_idx}',
             '-MMD', '-MF', f'_out/trisc_nc_vis_{t_idx}.d',
             '-nostdlib', '-Wl,-T,src/trisc.ld', f'-Wl,--defsym=trisc_base={base_addr}',
             '-Wl,--defsym=trisc_bytes=0x8000', '-Wl,--no-warn-rwx-segments', '-o', f'_out/trisc_nc_vis_{t_idx}.elf',
             'src/trisc_entry.S', 'src/trisc_nc_vis.cpp'],
        )
    # --- /S6_VISION ---

    ctx.rule(':build', ['_out/tt-lab', '_out/test-core', '_out/test-serve', '_out/kernels_sfpu.effects'])

    ctx.rule('_out/core-test.stamp', '_out/test-core',
             cmd=['/bin/sh', '-c', '_out/test-core && touch _out/core-test.stamp'], allow_output=True)
    ctx.rule('_out/sfpu-test.stamp', ['tools/sfpu.py', 'src/kernels.sfpu', 'src/ckernel_ops.h'],
             cmd=['/bin/sh', '-c', 'python3 tools/sfpu.py --self-test && touch _out/sfpu-test.stamp'],
             allow_output=True)
    ctx.rule('_out/ab-test.stamp', 'tools/ab.py',
             cmd=['/bin/sh', '-c', 'python3 tools/ab.py --self-test && touch _out/ab-test.stamp'],
             allow_output=True)
    ctx.rule('_out/collectives-test.stamp', ['tools/collectives.py', 'src/constants.h', 'src/tt_backend.cpp'],
             cmd=['/bin/sh', '-c', 'python3 tools/collectives.py --self-test && touch _out/collectives-test.stamp'],
             allow_output=True)
    ctx.rule('_out/host-dispatch-test.stamp', '_out/test-host-dispatch',
             cmd=['/bin/sh', '-c', '_out/test-host-dispatch && touch _out/host-dispatch-test.stamp'],
             allow_output=True)
    ctx.rule('_out/serve-test.stamp', '_out/test-serve',
             cmd=['/bin/sh', '-c', '_out/test-serve && touch _out/serve-test.stamp'], allow_output=True)
    ctx.rule(':test', ['_out/core-test.stamp', '_out/sfpu-test.stamp', '_out/ab-test.stamp',
                       '_out/collectives-test.stamp', '_out/host-dispatch-test.stamp', '_out/serve-test.stamp'])

    # --- DEEPSEEK_V41_STORE ---
    add_fw_bin_inc(
        'brisc_ds_dec',
        ['src/brisc_entry.S', 'src/brisc_ds_dec.cpp', 'src/brisc_nc_dec.ld'],
        [sfpi_gxx, *sfpi_opts, '-Isrc', '-MMD', '-MF', '_out/brisc_ds_dec.d', '-nostdlib',
         '-Wl,-T,src/brisc_nc_dec.ld', '-Wl,--no-warn-rwx-segments',
         '-o', '_out/brisc_ds_dec.elf', 'src/brisc_entry.S', 'src/brisc_ds_dec.cpp'],
    )
    ds_fw_incs = ['_out/brisc_ds_dec.inc']
    for role, risc_id, base_addr, limit_addr, stack_top in (
        ('ncrisc', 1, '0x157000', '0x15C000', '0xFFB02000'),
        ('trisc0', 2, '0x15C000', '0x163000', '0xFFB01000'),
        ('trisc1', 3, '0x163000', '0x170000', '0xFFB01000'),
        ('trisc2', 4, '0x170000', '0x177000', '0xFFB01000'),
    ):
        w_name = f'worker_ds_dec_{role}'
        ds_fw_incs.append(f'_out/{w_name}.inc')
        add_fw_bin_inc(
            w_name,
            ['src/worker_5r_entry.S', 'src/worker_ds_dec.cpp', 'src/worker_5r_dec.ld'],
            [sfpi_gxx, *sfpi_opts, '-Isrc', f'-DDS_WORKER_RISC={risc_id}',
             f'-DWORKER_5R_STACK_TOP={stack_top}', '-MMD', '-MF', f'_out/{w_name}.d',
             '-nostdlib', '-Wl,-T,src/worker_5r_dec.ld', f'-Wl,--defsym=WORKER_5R_BASE={base_addr}',
             f'-Wl,--defsym=WORKER_5R_LIMIT={limit_addr}',
             '-Wl,--no-warn-rwx-segments', '-o', f'_out/{w_name}.elf',
             'src/worker_5r_entry.S', 'src/worker_ds_dec.cpp'],
        )
    for ds_file in ('ds_safetensors.cpp', 'ds_expert_store.cpp', 'ds_model_loader.cpp', 'ds_dspark.cpp',
                    'ds_weight_cache.cpp', 'test_ds_store.cpp'):
        ds_obj = f'_out/{ds_file.replace(".cpp", ".o")}'
        ctx.rule(ds_obj, f'src/{ds_file}',
                 cmd=['g++', *compile_opts, '-MMD', '-c', f'src/{ds_file}', '-o', ds_obj],
                 depfile=ds_obj.replace('.o', '.d'))
    ctx.rule('_out/ds_cpu_experts.o', 'src/ds_cpu_experts.cpp',
             cmd=['g++', *compile_opts, '-march=native', '-Wno-psabi', '-MMD', '-c',
                  'src/ds_cpu_experts.cpp', '-o', '_out/ds_cpu_experts.o'],
             depfile='_out/ds_cpu_experts.d')
    ctx.rule('_out/test_ds_dec_stage1.o', ['src/test_ds_dec_stage1.cpp', *ds_fw_incs],
             cmd=['g++', *compile_opts, '-MMD', '-c', 'src/test_ds_dec_stage1.cpp', '-o', '_out/test_ds_dec_stage1.o'],
             depfile='_out/test_ds_dec_stage1.d')
    ctx.rule('_out/test_ds_stage2_matmul.o', ['src/test_ds_stage2_matmul.cpp', *ds_fw_incs],
             cmd=['g++', *compile_opts, '-MMD', '-c', 'src/test_ds_stage2_matmul.cpp', '-o', '_out/test_ds_stage2_matmul.o'],
             depfile='_out/test_ds_stage2_matmul.d')
    ctx.rule('_out/test_ds_stage3_layer0.o', ['src/test_ds_stage3_layer0.cpp', *ds_fw_incs],
             cmd=['g++', *compile_opts, '-MMD', '-c', 'src/test_ds_stage3_layer0.cpp', '-o', '_out/test_ds_stage3_layer0.o'],
             depfile='_out/test_ds_stage3_layer0.d')
    ctx.rule('_out/test_ds_stage3_full40.o', ['src/test_ds_stage3_full40.cpp', *ds_fw_incs],
             cmd=['g++', *compile_opts, '-MMD', '-c', 'src/test_ds_stage3_full40.cpp', '-o', '_out/test_ds_stage3_full40.o'],
             depfile='_out/test_ds_stage3_full40.d')
    ctx.rule('_out/test_ds_stage5_dspark.o', ['src/test_ds_stage5_dspark.cpp', *ds_fw_incs],
             cmd=['g++', *compile_opts, '-MMD', '-c', 'src/test_ds_stage5_dspark.cpp', '-o', '_out/test_ds_stage5_dspark.o'],
             depfile='_out/test_ds_stage5_dspark.d')
    ctx.rule('_out/test_ds_stage5_spec.o', ['src/test_ds_stage5_spec.cpp', *ds_fw_incs],
             cmd=['g++', *compile_opts, '-MMD', '-c', 'src/test_ds_stage5_spec.cpp', '-o', '_out/test_ds_stage5_spec.o'],
             depfile='_out/test_ds_stage5_spec.d')
    ds_store_test_objs = ['_out/test_ds_store.o', '_out/ds_safetensors.o', '_out/ds_expert_store.o',
                          '_out/ds_model_loader.o', '_out/ds_weight_cache.o', '_out/ds_cpu_experts.o',
                          '_out/requant.o', '_out/yyjson.o']
    ctx.rule('_out/test-ds-store', ds_store_test_objs,
             cmd=['g++', *compile_opts, *ds_store_test_objs, '-o', '_out/test-ds-store', '-lpthread'])
    ds_stage1_objs = ['_out/test_ds_dec_stage1.o', '_out/tt_backend.o', '_out/tensor.o', '_out/requant.o',
                      '_out/unicode.o', '_out/tt_matvec_v3.o', '_out/tt_matvec_v4.o',
                      '_out/ds_safetensors.o', '_out/ds_expert_store.o', '_out/yyjson.o', '_out/json.o']
    ctx.rule('_out/test-ds-dec-stage1', ds_stage1_objs,
             cmd=['g++', *compile_opts, *ds_stage1_objs, '-o', '_out/test-ds-dec-stage1', '-ldl', '-lpthread'])
    ds_stage2_objs = ['_out/test_ds_stage2_matmul.o', '_out/tt_backend.o', '_out/tensor.o', '_out/requant.o',
                      '_out/unicode.o', '_out/tt_matvec_v3.o', '_out/tt_matvec_v4.o',
                      '_out/ds_safetensors.o', '_out/ds_expert_store.o', '_out/yyjson.o', '_out/json.o']
    ctx.rule('_out/test-ds-stage2-matmul', ds_stage2_objs,
             cmd=['g++', *compile_opts, *ds_stage2_objs, '-o', '_out/test-ds-stage2-matmul', '-ldl', '-lpthread'])
    ds_stage3_objs = ['_out/test_ds_stage3_layer0.o', '_out/tt_backend.o', '_out/tensor.o', '_out/requant.o',
                      '_out/unicode.o', '_out/tt_matvec_v3.o', '_out/tt_matvec_v4.o',
                      '_out/ds_safetensors.o', '_out/ds_expert_store.o', '_out/ds_model_loader.o',
                      '_out/yyjson.o', '_out/json.o']
    ctx.rule('_out/test-ds-stage3-layer0', ds_stage3_objs,
             cmd=['g++', *compile_opts, *ds_stage3_objs, '-o', '_out/test-ds-stage3-layer0', '-ldl', '-lpthread'])
    ds_stage3b_objs = ['_out/test_ds_stage3_full40.o', '_out/tt_backend.o', '_out/tensor.o', '_out/requant.o',
                       '_out/unicode.o', '_out/tt_matvec_v3.o', '_out/tt_matvec_v4.o',
                       '_out/ds_safetensors.o', '_out/ds_expert_store.o', '_out/ds_model_loader.o',
                       '_out/yyjson.o', '_out/json.o']
    ctx.rule('_out/test-ds-stage3-full40', ds_stage3b_objs,
             cmd=['g++', *compile_opts, *ds_stage3b_objs, '-o', '_out/test-ds-stage3-full40', '-ldl', '-lpthread'])
    ds_stage5_objs = ['_out/test_ds_stage5_dspark.o', '_out/tt_backend.o', '_out/tensor.o', '_out/requant.o',
                      '_out/unicode.o', '_out/tt_matvec_v3.o', '_out/tt_matvec_v4.o',
                      '_out/ds_safetensors.o', '_out/ds_expert_store.o', '_out/ds_model_loader.o',
                      '_out/ds_dspark.o', '_out/yyjson.o', '_out/json.o']
    ctx.rule('_out/test-ds-stage5-dspark', ds_stage5_objs,
             cmd=['g++', *compile_opts, *ds_stage5_objs, '-o', '_out/test-ds-stage5-dspark', '-ldl', '-lpthread'])
    ds_stage5_spec_objs = ['_out/test_ds_stage5_spec.o', '_out/tt_backend.o', '_out/tensor.o', '_out/requant.o',
                           '_out/unicode.o', '_out/tt_matvec_v3.o', '_out/tt_matvec_v4.o',
                           '_out/ds_safetensors.o', '_out/ds_expert_store.o', '_out/ds_model_loader.o',
                           '_out/ds_dspark.o', '_out/ds_weight_cache.o', '_out/ds_cpu_experts.o',
                           '_out/yyjson.o', '_out/json.o']
    ctx.rule('_out/test-ds-stage5-spec', ds_stage5_spec_objs,
             cmd=['g++', *compile_opts, *ds_stage5_spec_objs, '-o', '_out/test-ds-stage5-spec', '-ldl', '-lpthread'])

    # Stage-6B: Servable C11 shared library (_out/libds_regen.so) & smoke test (_out/test-ds-c-api)
    pic_opts = [*compile_opts, '-fPIC']
    ds_pic_objs = []
    ctx.rule('_out/ds_c_api.pic.o', ['src/ds_c_api.cpp', 'src/ds_c_api.h', *ds_fw_incs],
             cmd=['g++', *pic_opts, '-MMD', '-c', 'src/ds_c_api.cpp', '-o', '_out/ds_c_api.pic.o'],
             depfile='_out/ds_c_api.pic.d')
    ds_pic_objs.append('_out/ds_c_api.pic.o')
    ctx.rule('_out/tt_backend.pic.o', ['src/tt_backend.cpp', *fw_incs],
             cmd=['g++', *pic_opts, '-MMD', '-c', 'src/tt_backend.cpp', '-o', '_out/tt_backend.pic.o'],
             depfile='_out/tt_backend.pic.d')
    ds_pic_objs.append('_out/tt_backend.pic.o')
    for pic_cpp in ('tensor.cpp', 'requant.cpp', 'unicode.cpp', 'json.cpp',
                    'ds_safetensors.cpp', 'ds_expert_store.cpp', 'ds_model_loader.cpp', 'ds_dspark.cpp',
                    'ds_weight_cache.cpp'):
        pic_obj = f'_out/{pic_cpp.replace(".cpp", ".pic.o")}'
        ctx.rule(pic_obj, f'src/{pic_cpp}',
                 cmd=['g++', *pic_opts, '-MMD', '-c', f'src/{pic_cpp}', '-o', pic_obj],
                 depfile=pic_obj.replace('.o', '.d'))
        ds_pic_objs.append(pic_obj)
    for isa in ('v3', 'v4'):
        pic_obj = f'_out/tt_matvec_{isa}.pic.o'
        ctx.rule(pic_obj, 'src/tt_matvec.cpp',
                 cmd=['g++', *pic_opts, f'-march=x86-64-{isa}', '-Wno-psabi', '-MMD',
                      '-c', 'src/tt_matvec.cpp', '-o', pic_obj],
                 depfile=pic_obj.replace('.o', '.d'))
        ds_pic_objs.append(pic_obj)
    ctx.rule('_out/ds_cpu_experts.pic.o', 'src/ds_cpu_experts.cpp',
             cmd=['g++', *pic_opts, '-march=native', '-Wno-psabi', '-MMD',
                  '-c', 'src/ds_cpu_experts.cpp', '-o', '_out/ds_cpu_experts.pic.o'],
             depfile='_out/ds_cpu_experts.pic.d')
    ds_pic_objs.append('_out/ds_cpu_experts.pic.o')
    ctx.rule('_out/yyjson.pic.o', 'third_party/yyjson/yyjson.c',
             cmd=['gcc', '-O3', '-march=x86-64-v3', '-fPIC', '-MMD',
                  '-c', 'third_party/yyjson/yyjson.c', '-o', '_out/yyjson.pic.o'],
             depfile='_out/yyjson.pic.d')
    ds_pic_objs.append('_out/yyjson.pic.o')

    ctx.rule('_out/libds_regen.so', ds_pic_objs,
             cmd=['g++', *pic_opts, '-shared', *ds_pic_objs, '-o', '_out/libds_regen.so', '-ldl', '-lpthread'])
    ctx.rule('_out/test_ds_c_api.o', ['src/test_ds_c_api.cpp', 'src/ds_c_api.h'],
             cmd=['g++', *compile_opts, '-MMD', '-c', 'src/test_ds_c_api.cpp', '-o', '_out/test_ds_c_api.o'],
             depfile='_out/test_ds_c_api.d')
    ctx.rule('_out/test-ds-c-api', ['_out/test_ds_c_api.o', '_out/libds_regen.so'],
             cmd=['g++', *compile_opts, '_out/test_ds_c_api.o', '-L_out', '-lds_regen',
                  '-Wl,-rpath,$ORIGIN', '-o', '_out/test-ds-c-api'])
    # --- /DEEPSEEK_V41_STORE ---

    # --- LING_33_FLASH ---
    for lg_file in ('ling_pack.cpp', 'ling_pack_cli.cpp', 'test_ling_pack.cpp'):
        lg_obj = f'_out/{lg_file.replace(".cpp", ".o")}'
        ctx.rule(lg_obj, f'src/{lg_file}',
                 cmd=['g++', *compile_opts, '-march=native', '-Wno-psabi', '-MMD', '-c', f'src/{lg_file}', '-o', lg_obj],
                 depfile=lg_obj.replace('.o', '.d'))
    ling_pack_common = ['_out/ling_pack.o', '_out/ds_safetensors.o', '_out/requant.o', '_out/yyjson.o']
    ctx.rule('_out/ling-pack-stream', ['_out/ling_pack_cli.o', *ling_pack_common],
             cmd=['g++', *compile_opts, '_out/ling_pack_cli.o', *ling_pack_common, '-o', '_out/ling-pack-stream', '-lpthread'])
    ctx.rule('_out/test-ling-pack', ['_out/test_ling_pack.o', *ling_pack_common],
             cmd=['g++', *compile_opts, '_out/test_ling_pack.o', *ling_pack_common, '-o', '_out/test-ling-pack', '-lpthread'])

    add_fw_bin_inc(
        'brisc_ling_dec',
        ['src/brisc_entry.S', 'src/brisc_ling_dec.cpp', 'src/ling_5risc_kernels.h', 'src/brisc_nc_dec.ld'],
        [sfpi_gxx, *sfpi_opts, '-Isrc', '-MMD', '-MF', '_out/brisc_ling_dec.d', '-nostdlib',
         '-Wl,-T,src/brisc_nc_dec.ld', '-Wl,--no-warn-rwx-segments',
         '-o', '_out/brisc_ling_dec.elf', 'src/brisc_entry.S', 'src/brisc_ling_dec.cpp'],
    )
    ling_fw_incs = ['_out/brisc_ling_dec.inc']
    for role, risc_id, base_addr, limit_addr, stack_top in (
        ('ncrisc', 1, '0x157000', '0x15C000', '0xFFB02000'),
        ('trisc0', 2, '0x15C000', '0x163000', '0xFFB01000'),
        ('trisc1', 3, '0x163000', '0x170000', '0xFFB01000'),
        ('trisc2', 4, '0x170000', '0x177000', '0xFFB01000'),
    ):
        w_name = f'worker_ling_dec_{role}'
        ling_fw_incs.append(f'_out/{w_name}.inc')
        add_fw_bin_inc(
            w_name,
            ['src/worker_5r_entry.S', 'src/worker_ling_dec.cpp', 'src/ling_5risc_kernels.h', 'src/worker_5r_dec.ld'],
            [sfpi_gxx, *sfpi_opts, '-Isrc', f'-DLING_WORKER_RISC={risc_id}',
             f'-DWORKER_5R_STACK_TOP={stack_top}', '-MMD', '-MF', f'_out/{w_name}.d',
             '-nostdlib', '-Wl,-T,src/worker_5r_dec.ld', f'-Wl,--defsym=WORKER_5R_BASE={base_addr}',
             f'-Wl,--defsym=WORKER_5R_LIMIT={limit_addr}',
             '-Wl,--no-warn-rwx-segments', '-o', f'_out/{w_name}.elf',
             'src/worker_5r_entry.S', 'src/worker_ling_dec.cpp'],
        )
    ctx.rule('_out/test_ling_sim.o', ['src/test_ling_sim.cpp', *ling_fw_incs],
             cmd=['g++', *compile_opts, '-MMD', '-c', 'src/test_ling_sim.cpp', '-o', '_out/test_ling_sim.o'],
             depfile='_out/test_ling_sim.d')
    ling_sim_objs = ['_out/test_ling_sim.o', '_out/ling_pack.o', '_out/tt_backend.o', '_out/tensor.o',
                     '_out/requant.o', '_out/unicode.o', '_out/tt_matvec_v3.o', '_out/tt_matvec_v4.o',
                     '_out/ds_safetensors.o', '_out/yyjson.o', '_out/json.o']
    ctx.rule('_out/test-ling-sim', ling_sim_objs,
             cmd=['g++', *compile_opts, *ling_sim_objs, '-o', '_out/test-ling-sim', '-ldl', '-lpthread'])
    ctx.rule('_out/test_ling_4chip.o', ['src/test_ling_4chip.cpp', *ling_fw_incs],
             cmd=['g++', *compile_opts, '-MMD', '-c', 'src/test_ling_4chip.cpp', '-o', '_out/test_ling_4chip.o'],
             depfile='_out/test_ling_4chip.d')
    ling_4chip_objs = ['_out/test_ling_4chip.o', '_out/ling_pack.o', '_out/tt_backend.o', '_out/tensor.o',
                       '_out/requant.o', '_out/unicode.o', '_out/tt_matvec_v3.o', '_out/tt_matvec_v4.o',
                       '_out/ds_safetensors.o', '_out/yyjson.o', '_out/json.o']
    ctx.rule('_out/test-ling-4chip', ling_4chip_objs,
             cmd=['g++', *compile_opts, *ling_4chip_objs, '-o', '_out/test-ling-4chip', '-ldl', '-lpthread'])

    # Full 72-layer Ling-3.3-flash + DSpark Engine + Native Tokenizer + libling_regen.so + ling-run + ling-serve
    for lg_eng_file in ('ling_expert_store.cpp', 'ling_engine.cpp', 'ling_tokenizer.cpp', 'ling_c_api.cpp',
                        'ling_cli.cpp', 'ling_serve.cpp', 'test_ling_tokenizer.cpp'):
        obj = f'_out/{lg_eng_file.replace(".cpp", ".o")}'
        deps = [f'src/{lg_eng_file}', *ling_fw_incs] if lg_eng_file == 'ling_engine.cpp' else f'src/{lg_eng_file}'
        ctx.rule(obj, deps,
                 cmd=['g++', *compile_opts, '-march=native', '-Wno-psabi', '-MMD', '-c', f'src/{lg_eng_file}', '-o', obj],
                 depfile=obj.replace('.o', '.d'))

    ling_pic_objs = []
    for pf in ('ling_expert_store.cpp', 'ling_engine.cpp', 'ling_tokenizer.cpp', 'ling_c_api.cpp', 'ling_pack.cpp',
               'ds_safetensors.cpp', 'tt_backend.cpp', 'tensor.cpp', 'requant.cpp', 'unicode.cpp',
               'tt_matvec_v3.cpp', 'tt_matvec_v4.cpp', 'json.cpp'):
        pobj = f'_out/{pf.replace(".cpp", ".pic.o")}'
        if pf in ('ling_expert_store.cpp', 'ling_engine.cpp', 'ling_tokenizer.cpp', 'ling_c_api.cpp', 'ling_pack.cpp'):
            deps = [f'src/{pf}', *ling_fw_incs] if pf == 'ling_engine.cpp' else f'src/{pf}'
            ctx.rule(pobj, deps,
                     cmd=['g++', *pic_opts, '-march=native', '-Wno-psabi', '-MMD', '-c', f'src/{pf}', '-o', pobj],
                     depfile=pobj.replace('.o', '.d'))
        ling_pic_objs.append(pobj)
    ling_pic_objs.append('_out/yyjson.pic.o')

    ctx.rule('_out/libling_regen.so', ling_pic_objs,
             cmd=['g++', *pic_opts, '-shared', *ling_pic_objs, '-o', '_out/libling_regen.so', '-ldl', '-lpthread'])

    ling_run_common = ['_out/ling_engine.o', '_out/ling_expert_store.o', '_out/ling_tokenizer.o', '_out/ling_pack.o',
                       '_out/ds_safetensors.o', '_out/tt_backend.o', '_out/tensor.o', '_out/requant.o',
                       '_out/unicode.o', '_out/tt_matvec_v3.o', '_out/tt_matvec_v4.o', '_out/yyjson.o', '_out/json.o']
    ctx.rule('_out/ling-run', ['_out/ling_cli.o', *ling_run_common],
             cmd=['g++', *compile_opts, '_out/ling_cli.o', *ling_run_common, '-o', '_out/ling-run', '-ldl', '-lpthread'])
    ctx.rule('_out/ling-serve', ['_out/ling_serve.o', *ling_run_common],
             cmd=['g++', *compile_opts, '_out/ling_serve.o', *ling_run_common, '-o', '_out/ling-serve', '-ldl', '-lpthread'])

    ling_tok_test_objs = ['_out/test_ling_tokenizer.o', '_out/ling_tokenizer.o', '_out/unicode.o', '_out/yyjson.o']
    ctx.rule('_out/test-ling-tokenizer', ling_tok_test_objs,
             cmd=['g++', *compile_opts, *ling_tok_test_objs, '-o', '_out/test-ling-tokenizer', '-lpthread'])

    ctx.rule('_out/test_ling_engine_sim.o', ['src/test_ling_engine_sim.cpp', 'src/ling_c_api.h'],
             cmd=['g++', *compile_opts, '-MMD', '-c', 'src/test_ling_engine_sim.cpp', '-o', '_out/test_ling_engine_sim.o'],
             depfile='_out/test_ling_engine_sim.d')
    ctx.rule('_out/test-ling-engine-sim', ['_out/test_ling_engine_sim.o', '_out/libling_regen.so'],
             cmd=['g++', *compile_opts, '_out/test_ling_engine_sim.o', '-L_out', '-lling_regen',
                  '-Wl,-rpath,$ORIGIN', '-o', '_out/test-ling-engine-sim'])
    # --- /LING_33_FLASH ---
