/**
 * CONCEPT 3: Race Condition & the Need for Synchronization
 * =========================================================
 * A race condition happens when multiple threads read-modify-write
 * a shared variable without coordination, causing incorrect results.
 *
 * counter++ is NOT atomic. It is actually three steps:
 *   1. READ  counter
 *   2. ADD   1
 *   3. WRITE counter
 * Two threads can interleave these steps and lose an update.
 */
public class RaceCondition {

    // ---- Unsafe counter ----
    static int unsafeCounter = 0;

    // ---- Safe counter using synchronized ----
    static int safeCounter = 0;

    static synchronized void incrementSafe() {
        safeCounter++;
        // Only ONE thread can execute this method at a time
        // because of the synchronized keyword
    }

    public static void main(String[] args) throws InterruptedException {
        System.out.println("=== Race Condition ===\n");
        int ITERATIONS = 10_000;

        // ---- UNSAFE: multiple threads share unsafeCounter without sync ----
        Thread u1 = new Thread(() -> {
            for (int i = 0; i < ITERATIONS; i++) unsafeCounter++;
        });
        Thread u2 = new Thread(() -> {
            for (int i = 0; i < ITERATIONS; i++) unsafeCounter++;
        });
        u1.start(); u2.start(); u1.join(); u2.join();
        System.out.println("Expected (unsafe)  : " + (ITERATIONS * 2));
        System.out.println("Actual   (unsafe)  : " + unsafeCounter);
        System.out.println("-> Lost updates due to race condition!\n");

        // ---- SAFE: synchronized method ----
        Thread s1 = new Thread(() -> {
            for (int i = 0; i < ITERATIONS; i++) incrementSafe();
        });
        Thread s2 = new Thread(() -> {
            for (int i = 0; i < ITERATIONS; i++) incrementSafe();
        });
        s1.start(); s2.start(); s1.join(); s2.join();
        System.out.println("Expected (safe)    : " + (ITERATIONS * 2));
        System.out.println("Actual   (safe)    : " + safeCounter);
        System.out.println("-> Correct! No lost updates.");

        // ---- Alternatively: use a synchronized block for finer control ----
        Object lockObj = new Object();
        int[] blockCounter = {0};
        Thread b1 = new Thread(() -> {
            for (int i = 0; i < ITERATIONS; i++) {
                synchronized (lockObj) {   // only this block is locked, not the whole method
                    blockCounter[0]++;
                }
            }
        });
        Thread b2 = new Thread(() -> {
            for (int i = 0; i < ITERATIONS; i++) {
                synchronized (lockObj) {
                    blockCounter[0]++;
                }
            }
        });
        b1.start(); b2.start(); b1.join(); b2.join();
        System.out.println("\nSync block counter : " + blockCounter[0] + "  (expected " + (ITERATIONS * 2) + ")");
    }
}
