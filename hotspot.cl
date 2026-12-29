// 与 OpenCV 默认的 BORDER_REFLECT_101 对齐。工作图固定为 640 × 512。
#pragma OPENCL FP_CONTRACT OFF
#define W 640
#define H 512
#define N (W * H)

int reflect(int i, int size) {
    return min((int)abs(i), 2 * size - 2 - i);
}

// hotspot.fusion 的三组双通道投影。
kernel void project(global const uchar *image, global const float2 *weights,
                    global float2 *planes) {
    int i = get_global_id(0);
    float3 v = convert_float3(vload3(i, image)) / 255.f;
    float r = v.z, g = v.y, b = v.x;
    float z[] = {r, g, b, r*r, g*g, b*b, r*g, g*b, r*b};
    for (int j = 0; j < 3; ++j) {
        float2 sum = 0;
        for (int k = 0; k < 9; ++k)
            sum += z[k] * weights[1 + j*9 + k];
        planes[i + j*N] = sum;
    }
}

constant int radius[] = {2, 7, 15};

kernel void horizontal(global const float2 *planes, global float2 *tmp) {
    int i = get_global_id(0), x = i % W, h = radius[i / N];
    float2 sum = 0;
    for (int k = -h; k <= h; ++k)
        sum += planes[i - x + reflect(x+k, W)];
    tmp[i] = sum;
}

kernel void vertical(global const float2 *tmp, global const float2 *weights,
                     global float2 *scores) {
    int i = get_global_id(0), y = i / W;
    float2 score = 0;
    for (int j = 0; j < 3; ++j) {
        int h = radius[j], size = 2*h+1;
        float2 sum = 0;
        for (int k = -h; k <= h; ++k)
            sum += tmp[j*N + i%W + W*reflect(y+k, H)];
        score += sum / (float)(size*size);
    }
    scores[i] = score + weights[0];
}

// 辅助框共用的颜色、正红色、绿色、g+b 和纹理残差。
kernel void features(global const uchar *image, global float4 *colors,
                     global float *texture) {
    int i = get_global_id(0), x = i % W, y = i / W;
    float3 p = convert_float3(vload3(i, image));
    float color = p.z - max(p.x, p.y), z = p.x + p.y;
    colors[i] = (float4)(color, max(color, 0.f), p.y, z);
    float sum = 0;
    for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx) {
            int j = reflect(y+dy, H)*W + reflect(x+dx, W);
            uchar3 q = vload3(j, image);
            sum += (int)q.x + (int)q.y;
        }
    texture[i] = fabs(z - sum/9.f);
}

// 前六个窗口对应 tracker9.response，后七个用于正红色、纹理和方差。
constant int widths[] = {5, 9, 27, 13, 39, 15, 15, 19, 5, 11, 11, 11, 13};

kernel void aux_rows(global const float4 *colors, global const float *texture,
                     global float *rows) {
    int i = get_global_id(0), x = i % W, j = i / N;
    int h = widths[j]/2;
    float sum = 0;
    for (int k = -h; k <= h; ++k) {
        int pos = i%N - x + reflect(x+k, W);
        float4 c = colors[pos];
        sum += j < 6 ? c.x : j < 9 ? c.y : j == 9 ? c.w :
               j == 10 ? c.w*c.w : j == 11 ? texture[pos] : c.z;
    }
    rows[i] = sum;
}

kernel void aux_cols(global const float *rows, global float *maps) {
    int i = get_global_id(0), y = i / W;
    float mean[13];
    for (int j = 0; j < 13; ++j) {
        int size = widths[j], h = size/2;
        float sum = 0;
        for (int k = -h; k <= h; ++k)
            sum += rows[j*N + i%W + W*reflect(y+k, H)];
        mean[j] = sum / (float)(size*size);
    }
    float contrast = max(.25f*(mean[1]-mean[2]) + .75f*(mean[3]-mean[4])
                         + .35f*mean[6], .55f*(mean[0]-mean[5]));
    int border = min(min(i%W, W-1-i%W), min(y, H-1-y));
    maps[i] = border < 4 || (mean[1] < 15 && mean[0] < 30) ? 0 : contrast;
    maps[N+i] = mean[7];
    float concentration = min(1.f, mean[8]/(4+mean[7])/6);
    float stddev = sqrt(max(mean[10]-mean[9]*mean[9], 0.f));
    maps[2*N+i] = border < 17 || mean[8] < 30 ? 0 :
                  stddev*mean[11]/(mean[12]+10)*concentration;
}
