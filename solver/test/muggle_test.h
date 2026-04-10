#ifndef MUGGLE_TEST_H
#define MUGGLE_TEST_H

#include <stdio.h>
#include <stdlib.h>

static int g_muggle_tests_run = 0;
static int g_muggle_tests_passed = 0;

#define MUGGLE_TEST(name) \
    void test_##name(); \
    void run_test_##name() { \
        printf("[RUN] %s\n", #name); \
        test_##name(); \
        printf("[PASS] %s\n", #name); \
        g_muggle_tests_passed++; \
        g_muggle_tests_run++; \
    } \
    void test_##name()

#define MUGGLE_ASSERT(condition) \
    do { \
        if (!(condition)) { \
            fprintf(stderr, "[FAIL] %s:%d: Assertion failed: %s\n", __FILE__, __LINE__, #condition); \
            exit(1); \
        } \
    } while (0)

#define MUGGLE_EXPECT_EQ(a, b) \
    do { \
        if ((a) != (b)) { \
            fprintf(stderr, "[FAIL] %s:%d: Expected equality failed: %s == %s\n", __FILE__, __LINE__, #a, #b); \
            exit(1); \
        } \
    } while (0)

#define MUGGLE_TEST_SUMMARY() \
    do { \
        printf("\n========================================\n"); \
        printf("Tests Run: %d\n", g_muggle_tests_run); \
        printf("Tests Passed: %d\n", g_muggle_tests_passed); \
        if (g_muggle_tests_run == g_muggle_tests_passed) { \
            printf("RESULT: SUCCESS\n"); \
        } else { \
            printf("RESULT: FAILURE\n"); \
            exit(1); \
        } \
        printf("========================================\n"); \
    } while (0)

#endif // MUGGLE_TEST_H
