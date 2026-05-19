import { test, expect } from '@playwright/test';

test.describe('Settings Page', () => {
  test('settings cards render', async ({ page }) => {
    await page.goto('/settings');
    await page.waitForLoadState('networkidle');

    const cards = page.locator('.card');
    expect(await cards.count()).toBeGreaterThanOrEqual(3);

    await expect(page.locator('text=连接配置')).toBeVisible();
    await expect(page.locator('text=生成参数')).toBeVisible();
    await expect(page.locator('text=系统操作')).toBeVisible();
  });

  test('sliders are interactive', async ({ page }) => {
    await page.goto('/settings');
    await page.waitForLoadState('networkidle');

    const tempSlider = page.locator('input[type="range"]').nth(1);
    await expect(tempSlider).toBeVisible();

    const originalValue = await tempSlider.inputValue();
    await tempSlider.evaluate(el => { (el as HTMLInputElement).value = '1.0'; el.dispatchEvent(new Event('input', { bubbles: true })); });
    const newValue = await tempSlider.inputValue();
    expect(newValue).not.toBe(originalValue);
  });
});
