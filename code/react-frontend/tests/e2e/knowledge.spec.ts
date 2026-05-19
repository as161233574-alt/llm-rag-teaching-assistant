import { test, expect } from '@playwright/test';

test.describe('Knowledge Page', () => {
  test('metric cards render', async ({ page }) => {
    await page.goto('/knowledge');
    await page.waitForLoadState('networkidle');

    const metricCards = page.locator('.metric-card');
    expect(await metricCards.count()).toBeGreaterThanOrEqual(3);

    await expect(page.locator('.metric-num').first()).toBeVisible();
    await expect(page.locator('.metric-lbl').first()).toBeVisible();
  });

  test('document grid or empty state renders', async ({ page }) => {
    await page.goto('/knowledge');
    await page.waitForLoadState('networkidle');

    const hasDocs = await page.locator('.doc-card').count() > 0;
    const hasEmpty = await page.locator('text=知识库为空').isVisible();
    expect(hasDocs || hasEmpty).toBeTruthy();
  });

  test('search section exists', async ({ page }) => {
    await page.goto('/knowledge');
    await page.waitForLoadState('networkidle');

    await expect(page.locator('input[placeholder="输入检索问题…"]')).toBeVisible();
    await expect(page.locator('button:has-text("搜索")')).toBeVisible();
  });
});
