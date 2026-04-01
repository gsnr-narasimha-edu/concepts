import java.util.concurrent.atomic.*;

/**
 * CONCEPT 7: Atomic Variables & volatile
 * ======================================
 * Two lighter-weight alternatives to synchronized for simple cases.
 *
 * volatile:
 *   - Guarantees VISIBILITY: every write to a volatile variable is
 *     immediately visible to all other threads (no CPU cache hiding).
 *   - Does NOT guarantee ATOMICITY: volatile int counter++ is still
 *     a read-modify-write race.
 *   - Use for: simple boolean flags, one-writer-many-readers patterns.
 *
 * Atomic classes (java.util.concurrent.atomic):
 *   - Guarantee both VISIBILITY and ATOMICITY using CPU-level CAS
 *     (Compare-And-Swap) — no locking needed.
 *   - AtomicInteger, AtomicLong, AtomicBoolean, AtomicReference, etc.
 *   - Much faster than synchronized for single-variable operations.
 */
public class AtomicAndVolatile {

    // volatile flag — safe for a simple stop signal
    static volatile boolean running = true;

    // AtomicInteger — safe counter without synchronized
    static AtomicInteger atomicCounter = new AtomicInteger(0);

    public static void main(String[] args) throws InterruptedException {
        System.out.println("=== Atomic Variables & volatile ===\n");

        // ---- 1. volatile stop flag ----
        System.out.println("-- volatile stop flag --");
        Thread worker = new Thread(() -> {
            int iterations = 0;
            while (running) {   // reads fresh value every iteration because volatile
                iterations++;
                try { Thread.sleep(10); } catch (InterruptedException e) { Thread.currentThread().interrupt(); }
            }
            System.out.println("  Worker stopped after " + iterations + " iterations.");
        });
        worker.start();
        Thread.sleep(150);
        running = false;   // visible to worker immediately because volatile
        worker.join();

        // ---- 2. AtomicInteger ----
        System.out.println("\n-- AtomicInteger (lock-free counter) --");
        int ITERATIONS = 10_000;
        Thread t1 = new Thread(() -> {
            for (int i = 0; i < ITERATIONS; i++) atomicCounter.incrementAndGet();
        });
        Thread t2 = new Thread(() -> {
            for (int i = 0; i < ITERATIONS; i++) atomicCounter.incrementAndGet();
        });
        t1.start(); t2.start(); t1.join(); t2.join();
        System.out.println("  Expected: " + (ITERATIONS * 2));
        System.out.println("  Actual  : " + atomicCounter.get() + "  (always correct!)");

        // ---- 3. AtomicReference — CAS-based update ----
        System.out.println("\n-- AtomicReference compareAndSet --");
        AtomicReference<String> ref = new AtomicReference<>("initial");
        boolean updated = ref.compareAndSet("initial", "updated");
        System.out.println("  CAS succeeded: " + updated + " | value: " + ref.get());
        boolean failed = ref.compareAndSet("initial", "again");   // old value wrong
        System.out.println("  CAS succeeded: " + failed  + " | value: " + ref.get());

        // ---- 4. Useful AtomicInteger operations ----
        System.out.println("\n-- Useful AtomicInteger operations --");
        AtomicInteger ai = new AtomicInteger(5);
        System.out.println("  getAndIncrement : " + ai.getAndIncrement() + "  (returns BEFORE increment, now=" + ai.get() + ")");
        System.out.println("  incrementAndGet : " + ai.incrementAndGet() + "  (returns AFTER  increment)");
        System.out.println("  addAndGet(10)   : " + ai.addAndGet(10));
        System.out.println("  getAndSet(0)    : " + ai.getAndSet(0) + "  (returns old value)");

        System.out.println("\nDone.");
    }
}
