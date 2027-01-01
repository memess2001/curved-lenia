/* Asymptotic Lenia on the bump z = h exp(-r^2/sigma^2), on a square grid in (x, y).
 *
 * Each source pixel j spreads u_j to the targets i within one kernel radius:
 *     U_i = sum_j W_ij u_j,   W_ij = integral over pixel j of K(d_g(x_i, y)) dA(y),
 * where d_g is the geodesic distance. Only pixels with u > eps are sources.
 *
 * The bump is symmetric under the 8 symmetries of the grid, so the weights of a
 * source at offset (x, y) from the centre equal those of (a, b) = (max, min) of
 * (|x|, |y|) up to reflection. Weights are stored in that folded orientation.
 */
#include <math.h>
#include <string.h>

typedef struct {
    int n, c, R;                 /* grid size, centre pixel, kernel radius (pixels) */
    int nr, nd, nc, nk, m, ns;   /* table sizes, samples per pixel side, stencil size */
    double sigma, H, rmax, dmax, scale;
    const float *q;              /* d_g / chord on a uniform (r, d, cos angle) grid, lengths in sigma */
    const float *k;              /* kernel profile on a uniform grid of d / R in [0, 1] */
    const int *half;             /* stencil half width of each row dy = -(R+1) .. R+1 */
} Geo;

static inline double table(const Geo *g, double r, double d, double c)
{
    double fr = r / g->rmax * (g->nr - 1), fd = d / g->dmax * (g->nd - 1), fc = (c + 1) / 2 * (g->nc - 1);
    int i = (int)fr, j = (int)fd, l = (int)fc;
    if (i > g->nr - 2) i = g->nr - 2;
    if (j > g->nd - 2) j = g->nd - 2;
    if (l > g->nc - 2) l = g->nc - 2;
    if (l < 0) l = 0;
    fr -= i; fd -= j; fc -= l;
    const float *p = g->q + ((size_t)i * g->nd + j) * g->nc + l, *s = p + (size_t)g->nd * g->nc;
    double a = (1 - fd) * (p[0] + fc * (p[1] - p[0])) + fd * (p[g->nc] + fc * (p[g->nc + 1] - p[g->nc]));
    double b = (1 - fd) * (s[0] + fc * (s[1] - s[0])) + fd * (s[g->nc] + fc * (s[g->nc + 1] - s[g->nc]));
    return a + fr * (b - a);
}

/* Geodesic distance (units of sigma) from the point (x, y) to (x + dx, y + dy). */
double distance(const Geo *g, double x, double y, double dx, double dy)
{
    double r = sqrt(x * x + y * y), d = sqrt(dx * dx + dy * dy);
    if (d == 0) return 0;
    double c = r > 1e-12 ? (dx * x + dy * y) / (r * d) : 1;
    double dz = g->H * (exp(-r * r) - exp(-((x + dx) * (x + dx) + (y + dy) * (y + dy))));
    return sqrt(d * d + dz * dz) * table(g, r, d, c);
}

/* Weights of the source pixel at offset (a, b) from the centre, for all stencil targets. */
void weights(const Geo *g, int a, int b, float *out)
{
    const double si = 1 / g->sigma, reach = g->R * si;
    double w[g->ns], z2[g->ns];
    float q0[g->ns];
    memset(w, 0, sizeof w);
    int t = 0;
    const double r0 = sqrt((double)a * a + (double)b * b) * si;
    for (int dy = -g->R - 1; dy <= g->R + 1; dy++)
        for (int dx = -g->half[dy + g->R + 1]; dx <= g->half[dy + g->R + 1]; dx++) {
            double x = (a + dx) * si, y = (b + dy) * si;
            z2[t] = g->H * exp(-x * x - y * y);
            /* d_g / chord varies on the scale of sigma, so one lookup per pixel is enough */
            double d = sqrt((double)(dx * dx + dy * dy)), c = d > 0 && r0 > 0 ? (dx * a + dy * b) * si / (d * r0) : 1;
            q0[t++] = (float)table(g, r0, fmin(d * si, g->dmax), c);
        }
    for (int sy = 0; sy < g->m; sy++)
        for (int sx = 0; sx < g->m; sx++) {
            double ox = (sx + 0.5) / g->m - 0.5, oy = (sy + 0.5) / g->m - 0.5;
            double x = (a + ox) * si, y = (b + oy) * si, r = sqrt(x * x + y * y);
            double z = g->H * exp(-r * r), area = sqrt(1 + 4 * r * r * z * z);
#ifdef LOOKUP_EVERY_SAMPLE
            double ex = r > 1e-12 ? x / r : 1, ey = r > 1e-12 ? y / r : 0;
#endif
            t = 0;
            for (int dy = -g->R - 1; dy <= g->R + 1; dy++) {
                double ty = (dy - oy) * si;
                int hw = g->half[dy + g->R + 1];
                for (int dx = -hw; dx <= hw; dx++, t++) {
                    double tx = (dx - ox) * si, d2 = tx * tx + ty * ty;
                    if (d2 >= reach * reach) continue;       /* d_g is never below the map distance */
                    double dz = z - z2[t];
#ifdef LOOKUP_EVERY_SAMPLE
                    double d = sqrt(d2), c = d > 1e-12 ? (tx * ex + ty * ey) / d : 1, q = table(g, r, d, c);
#else
                    double q = q0[t];
#endif
                    double f = sqrt(d2 + dz * dz) * q / reach * (g->nk - 1);
                    if (f >= g->nk - 1) continue;
                    int i = (int)f;
                    w[t] += area * (g->k[i] + (f - i) * (g->k[i + 1] - g->k[i]));
                }
            }
        }
    for (t = 0; t < g->ns; t++) out[t] = (float)(w[t] * g->scale);
}

static inline void spread(const Geo *g, const float *w, double v, double *acc, int n, int row, int col, int srow, int scol)
{
    /* target (row + srow*dy, col + scol*dx) receives v * w[dy, dx] */
    for (int dy = -g->R - 1; dy <= g->R + 1; dy++) {
        int hw = g->half[dy + g->R + 1];
        double *p = acc + (size_t)(row + srow * dy) * n + col;
        if (scol > 0) { p -= hw; for (int i = 0; i <= 2 * hw; i++) p[i] += v * w[i]; }
        else          { p += hw; for (int i = 0; i <= 2 * hw; i++) p[-i] += v * w[i]; }
        w += 2 * hw + 1;
    }
}

/* Averaging the kernel over pixels blurs it slightly, and by more where the surface is
 * steep. The blur of a one-pixel box is known, so undo it on u: this is the inverse of the
 * box average to sixth order in the pixel size, applied along x and then y. */
static const double SHARPEN[4] = {
    1 + 1 / 12. + 6 * 3 / 640. + 20 * 5 / 7168., -1 / 24. - 4 * 3 / 640. - 15 * 5 / 7168.,
    3 / 640. + 6 * 5 / 7168., -5 / 7168.};

static inline double sharpened(const double *p, int n)
{
    double v = 0;
    for (int j = -3; j <= 3; j++) {
        const double *q = p + (long)j * n;
        v += SHARPEN[j < 0 ? -j : j] * (SHARPEN[0] * q[0] + SHARPEN[1] * (q[1] + q[-1]) +
                                        SHARPEN[2] * (q[2] + q[-2]) + SHARPEN[3] * (q[3] + q[-3]));
    }
    return v;
}

/* U = W u inside box +- (R+1), box = {y0, y1, x0, x1} inclusive. Ut is scratch of the same size. */
void convolve(const Geo *g, const float *store, const int *slot, const float *flat,
              const double *u, double *U, double *Ut, const int *box, double eps)
{
    int n = g->n, pad = g->R + 1, y0 = box[0] - pad, y1 = box[1] + pad, x0 = box[2] - pad, x1 = box[3] + pad;
    for (int y = y0; y <= y1; y++) memset(U + (size_t)y * n + x0, 0, sizeof(double) * (x1 - x0 + 1));
    for (int x = x0; x <= x1; x++) memset(Ut + (size_t)x * n + y0, 0, sizeof(double) * (y1 - y0 + 1));
    for (int y = box[0]; y <= box[1]; y++)
        for (int x = box[2]; x <= box[3]; x++) {
            if (u[(size_t)y * n + x] <= eps) continue;
            double v = sharpened(u + (size_t)y * n + x, n);
            int s = slot[(size_t)y * n + x], X = x - g->c, Y = y - g->c, sx = X < 0 ? -1 : 1, sy = Y < 0 ? -1 : 1;
            if (s < 0) spread(g, flat, v, U, n, y, x, 1, 1);
            else if (X * sx >= Y * sy) spread(g, store + (size_t)s * g->ns, v, U, n, y, x, sy, sx);
            else spread(g, store + (size_t)s * g->ns, v, Ut, n, x, y, sx, sy);
        }
    for (int y = y0; y <= y1; y++)
        for (int x = x0; x <= x1; x++) U[(size_t)y * n + x] += Ut[(size_t)x * n + y];
}

/* Give weights to sources that have just become active and free those that no longer are.
 * slot: >= 0 stored, -1 flat, -2 curved but not stored. owner: pixel of each slot, or -1. */
int roll(const Geo *g, float *store, int *slot, long long *owner, int nslots,
         const double *u, const int *box, double eps)
{
    int n = g->n, next = 0;
    for (int s = 0; s < nslots; s++)
        if (owner[s] >= 0 && u[owner[s]] <= eps) { slot[owner[s]] = -2; owner[s] = -1; }
    for (int y = box[0]; y <= box[1]; y++)
        for (int x = box[2]; x <= box[3]; x++) {
            size_t j = (size_t)y * n + x;
            if (u[j] <= eps || slot[j] != -2) continue;
            while (next < nslots && owner[next] >= 0) next++;
            if (next == nslots) return -1;
            int a = x > g->c ? x - g->c : g->c - x, b = y > g->c ? y - g->c : g->c - y;
            weights(g, a > b ? a : b, a > b ? b : a, store + (size_t)next * g->ns);
            slot[j] = next; owner[next] = j;
        }
    return 0;
}

/* One Euler step of du/dt = T(U) - u. zinv (may be NULL) multiplies U. Returns 0, or 1 if
 * nothing is left, 2 if the pattern reached the edge of the grid. */
int advance(const Geo *g, const double *zinv, double *u, const double *U, int *box,
            double dt, double mu, double sig, double eps)
{
    int n = g->n, pad = g->R + 1, y0 = box[0] - pad, y1 = box[1] + pad, x0 = box[2] - pad, x1 = box[3] + pad;
    int b0 = n, b1 = -1, b2 = n, b3 = -1;
    for (int y = y0; y <= y1; y++)
        for (int x = x0; x <= x1; x++) {
            size_t j = (size_t)y * n + x;
            double v = zinv ? U[j] * zinv[j] : U[j], e = (v - mu) / sig;
            double w = u[j] + dt * (exp(-e * e / 2) - u[j]);
            if (w <= 1e-14) w = 0;
            u[j] = w;
            if (w > eps) {
                if (y < b0) b0 = y;
                if (y > b1) b1 = y;
                if (x < b2) b2 = x;
                if (x > b3) b3 = x;
            }
        }
    box[0] = b0; box[1] = b1; box[2] = b2; box[3] = b3;
    if (b1 < 0) return 1;
    return b0 <= pad || b2 <= pad || b1 >= n - 1 - pad || b3 >= n - 1 - pad ? 2 : 0;
}
