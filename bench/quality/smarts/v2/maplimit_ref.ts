export async function mapLimit<T, R>(
  items: T[],
  limit: number,
  fn: (item: T, index: number) => Promise<R>,
): Promise<R[]> {
  if (!Number.isInteger(limit) || limit < 1) throw new RangeError("limit must be an integer >= 1");
  const results: R[] = new Array(items.length);
  let next = 0;
  let failed = false;
  return new Promise<R[]>((resolve, reject) => {
    let active = 0;
    let done = 0;
    if (items.length === 0) return resolve(results);
    const launch = () => {
      while (!failed && active < limit && next < items.length) {
        const i = next++;
        active++;
        let p: Promise<R>;
        try {
          p = Promise.resolve(fn(items[i], i));
        } catch (e) {
          p = Promise.reject(e);
        }
        p.then(
          (v) => {
            results[i] = v;
            active--;
            done++;
            if (failed) return;
            if (done === items.length) resolve(results);
            else launch();
          },
          (e) => {
            active--;
            if (!failed) {
              failed = true;
              reject(e);
            }
          },
        );
      }
    };
    launch();
  });
}
