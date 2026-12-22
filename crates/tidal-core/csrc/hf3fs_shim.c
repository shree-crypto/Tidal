// SPDX-License-Identifier: AGPL-3.0-only
// Read refinement planes from a DeepSeek 3FS mount through its user-space ring I/O (USRBIO,
// vendor/3fs, MIT). The 3FS client library is loaded at run time. Untested: needs a 3FS cluster.
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "hf3fs_usrbio.h"

struct fns {
    int (*extract)(char *, int, const char *);
    int (*iovcreate)(struct hf3fs_iov *, const char *, size_t, size_t, int);
    int (*iorcreate4)(struct hf3fs_ior *, const char *, int, bool, int, int, int, uint64_t);
    int (*reg_fd)(int, uint64_t);
    int (*prep_io)(const struct hf3fs_ior *, const struct hf3fs_iov *, bool, void *, int, size_t,
                   uint64_t, const void *);
    int (*submit)(const struct hf3fs_ior *);
    int (*wait)(const struct hf3fs_ior *, struct hf3fs_cqe *, int, int, const struct timespec *);
};

struct ctx {
    struct fns f;
    struct hf3fs_iov iov;
    struct hf3fs_ior ior;
    int fd;
    size_t cap;
};

#define SYM(n, s) do { *(void **)&c->f.n = dlsym(h, s); if (!c->f.n) { snprintf(err, len, "missing %s", s); goto bad; } } while (0)

int tidal_hf3fs_open(const char *lib, const char *path, size_t cap, void **out, char *err, int len) {
    struct ctx *c = calloc(1, sizeof *c);
    if (!c) { snprintf(err, len, "out of memory"); return -1; }
    void *h = dlopen(lib, RTLD_NOW | RTLD_LOCAL);
    if (!h) { snprintf(err, len, "dlopen %s: %s", lib, dlerror()); goto bad; }
    SYM(extract, "hf3fs_extract_mount_point");
    SYM(iovcreate, "hf3fs_iovcreate");
    SYM(iorcreate4, "hf3fs_iorcreate4");
    SYM(reg_fd, "hf3fs_reg_fd");
    SYM(prep_io, "hf3fs_prep_io");
    SYM(submit, "hf3fs_submit_ios");
    SYM(wait, "hf3fs_wait_for_ios");
    char mp[256];
    int r = c->f.extract(mp, sizeof mp, path);
    if (r < 0 || r > (int)sizeof mp) { snprintf(err, len, "%s is not on a 3FS mount", path); goto bad; }
    if ((r = c->f.iovcreate(&c->iov, mp, cap, 0, -1)) < 0) { snprintf(err, len, "hf3fs_iovcreate: %d", r); goto bad; }
    if ((r = c->f.iorcreate4(&c->ior, mp, 16, true, 0, 0, -1, 0)) < 0) { snprintf(err, len, "hf3fs_iorcreate4: %d", r); goto bad; }
    c->fd = open(path, O_RDONLY);
    if (c->fd < 0) { snprintf(err, len, "open %s: %s", path, strerror(errno)); goto bad; }
    if ((r = c->f.reg_fd(c->fd, 0)) > 0) { snprintf(err, len, "hf3fs_reg_fd: %d", r); goto bad; }
    c->cap = cap;
    *out = c;
    return 0;
bad:
    free(c);
    return -1;
}

// Blocking read of len bytes at off into dst. Not thread safe: callers hold a lock.
int tidal_hf3fs_read(void *vc, void *dst, size_t off, size_t len, char *err, int elen) {
    struct ctx *c = vc;
    while (len > 0) {
        size_t n = len < c->cap ? len : c->cap;
        int r = c->f.prep_io(&c->ior, &c->iov, true, c->iov.base, c->fd, off, n, NULL);
        if (r < 0) { snprintf(err, elen, "hf3fs_prep_io: %d", r); return -1; }
        if ((r = c->f.submit(&c->ior)) < 0) { snprintf(err, elen, "hf3fs_submit_ios: %d", r); return -1; }
        struct hf3fs_cqe cqe;
        do { r = c->f.wait(&c->ior, &cqe, 1, 1, NULL); } while (r == 0);
        if (r < 0 || cqe.result < 0) { snprintf(err, elen, "hf3fs read: %d/%ld", r, (long)cqe.result); return -1; }
        size_t got = (size_t)cqe.result;
        // never copy more than was asked for, whatever the library reports
        if (got > n) { snprintf(err, elen, "hf3fs read: %zu bytes for a %zu-byte request", got, n); return -1; }
        memcpy(dst, c->iov.base, got);
        if (got < n) return 0;  // end of file
        dst = (char *)dst + got; off += got; len -= got;
    }
    return 0;
}
