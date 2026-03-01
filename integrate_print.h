#pragma once
#include<iostream>
#include"types.h"

class ThreadBlock {
public:
    u32 x;
    u32 y;
    u32 z;

    ThreadBlock(u32 x=0, u32 y=0, u32 z=0) {
        this->x = x;
        this->y = y;
        this->z = z;
    }
};

// 打印softmax的中间结果
template<class T>
void print_softmax(T* query, T* key, T* value,
    // 打印时关注的线程块
    ThreadBlock thread_block,
    u32 id_warp,
    u32 seq_len,
    u32 head_num=32,
    u32 head_dim=128,
    // 在参数里面添加一个输出流用于打印log
    std::ostream& log_stream = std::cout) {
    // 当前线程块负责计算的query的起始位置
    u32 query_offset = thread_block.x * 8*4*head_dim +
        thread_block.y*seq_len*head_dim +
        id_warp*head_dim*8;
    // query的头指针
    T* query_head = query + query_offset;

    // 初始化矩阵相乘结果的矩阵
    float output[8*16] = {0.0f};
    
    // 执行完整的8次循环
    for(u32 id_loop=0;id_loop<8;++id_loop) {
        // 准备当前轮次的循环指针
        T* curr_key_head = key + 16*id_loop;
        // 当前轮次的query头指针
        T* loop_query_head = query_head + 16*id_loop;
        // 执行矩阵相乘的计算
        for(u32 m=0;m<16;++m) {
            // 当前行的key头指针
            T* key_head = curr_key_head + m*head_dim;
            for(u32 n=0;n<8;++n) {
                // 当前行的query
                T* curr_query_head = loop_query_head + n*head_dim;
                float sum = 0;
                for(u32 k=0;k<16;++k) {
                    sum += (float)curr_query_head[k] * (float)key_head[k];
                }
                output[m*8+n] += sum;
            }
        }
    }

    // 打印output矩阵的前8行
    log_stream << "Thread Block (" << thread_block.x << ", " << thread_block.y << "), Warp " 
        << id_warp << " - Output Matrix: " << std::endl;
    for(u32 m=0;m<8;++m) {
        for(u32 n=0;n<8;++n) {
            log_stream << output[m*8+n] << " ";
        }
        log_stream << std::endl;
    }

    // 准备每一行query的最大值
    float max_values[8];
    for(u32 n=0;n<8;++n) {
        // output里面当前行的头指针
        float* curr_output_row = output + n*8;
        // 寻找当前行的最大值
        float temp_max = -1e5f;
        for(u32 k=0;k<8;++k) {
            if(curr_output_row[k] > temp_max) {
                temp_max = curr_output_row[k];
            }
        }
        max_values[n] = temp_max;
    }

    // 打印每个query行的最大值
    // log_stream << "Thread Block (" << thread_block.x << ", " << thread_block.y << "), Warp " 
    //     << id_warp << " - Max Values per Query Row: ";
    // for(u32 n=0;n<8;++n) {
    //     log_stream << max_values[n] << " ";
    // }
    // log_stream << std::endl;
}