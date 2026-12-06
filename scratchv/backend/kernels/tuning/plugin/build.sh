#!/bin/sh
# 构建缓存插件：qemu_cache_plugin.c -> cache.so
#
# 需要 gcc。本目录自带一份最小的 qemu-plugin.h（只声明用到的 ABI 符号，
# 不是 QEMU 的完整头文件），默认直接用它，不需要联网。若要用系统里与
# qemu-riscv32 匹配的完整头文件，设 QEMU_PLUGIN_HDR=/path/to/qemu-plugin.h；
# 本地头文件缺失时，脚本才会尝试从 QEMU 上游拉取。头文件版本必须与
# qemu-riscv32 匹配，否则 QEMU 会拒绝加载。
#
# 用法：
#   sh build.sh
#   QEMU_TAG=v6.2.0 sh build.sh
#   QEMU_PLUGIN_HDR=/usr/include/qemu-plugin.h sh build.sh
set -e

HERE=$(cd "$(dirname "$0")" && pwd)
HDR="$HERE/qemu-plugin.h"
OUT="$HERE/cache.so"

if [ -n "$QEMU_PLUGIN_HDR" ]; then
    HDR="$QEMU_PLUGIN_HDR"
fi

if [ ! -f "$HDR" ]; then
    if [ -z "$QEMU_TAG" ] && command -v qemu-riscv32 >/dev/null 2>&1; then
        QEMU_VER=$(qemu-riscv32 --version 2>/dev/null \
            | sed -n 's/.*version \([0-9][0-9.]*\).*/\1/p' | head -1)
        [ -n "$QEMU_VER" ] && QEMU_TAG="v$QEMU_VER"
    fi
    QEMU_TAG="${QEMU_TAG:-v6.2.0}"
    HDR="$HERE/qemu-plugin.h"
    echo "[build] 拉取 qemu-plugin.h ($QEMU_TAG) ..."
    curl -sL --noproxy '*' \
        "https://cdn.jsdelivr.net/gh/qemu/qemu@${QEMU_TAG}/include/qemu/qemu-plugin.h" \
        -o "$HDR"
fi

if ! grep -q "qemu_plugin_register_vcpu_mem_cb" "$HDR" 2>/dev/null; then
    echo "[build] 头文件获取失败或不完整: $HDR" >&2
    exit 1
fi

echo "[build] 编译 cache.so ..."
gcc -O2 -fPIC -shared -I"$(dirname "$HDR")" -o "$OUT" \
    "$HERE/qemu_cache_plugin.c"
echo "[build] 完成 -> $OUT"

# 自检：加载插件跑一个空程序，能打印统计行才算成功
if command -v qemu-riscv32 >/dev/null 2>&1; then
    TMP=$(mktemp -d)
    printf '.option norvc\n.option norelax\n.text\n.globl _start\n_start:\n li a0,0\n li a7,93\n ecall\n' > "$TMP/t.s"
    if clang --target=riscv32-linux-gnu -march=rv32im -mabi=ilp32 -nostdlib \
             -static -fuse-ld=lld -Wl,--no-relax "$TMP/t.s" -o "$TMP/t.elf" 2>/dev/null; then
        if qemu-riscv32 -d plugin -plugin "$OUT" "$TMP/t.elf" 2>&1 \
                | grep -q QEMU_CACHE; then
            echo "[build] 自检通过"
        else
            echo "[build] 警告：插件加载后没有输出，可能与 qemu 版本不匹配" >&2
        fi
    fi
    rm -rf "$TMP"
fi
